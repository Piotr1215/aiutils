"""The commands as a shell sees them, with fake runners in place of the models."""
import http.server
import json
import math
import os
import pathlib
import signal
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from importlib.machinery import SourceFileLoader

import rules

sys.dont_write_bytecode = True
pii = SourceFileLoader("pii", str(ROOT / "pii")).load_module()
semuniq = SourceFileLoader("semuniq", str(ROOT / "semuniq")).load_module()
NAMES = {"Anna Schmidt": "person", "030 1234567": "phone_number", "a@example.com": "email", "4111": "phone_number",
         "1234 5678 9012 3456": "payment_card", "regex": "email", "[person]": "person", "Grafana": "person", "@anna": "person", "person": "person", "[person], [phone]": "person", "a at b dot de": "email"}


# classif each: two lines are the same when their last words are; "maybe" is unsure
FAKE_JUDGE = """#!/usr/bin/env python3
import json, pathlib, sys
items = sys.argv[4:]
if any("BREAK" in x for x in items):
    sys.exit("no model")
# SLOW is never scored; COLD only from the second call on, as while a model loads
cold = pathlib.Path(__file__).with_name("warm")
skip = ["SLOW"] + ["COLD"] * (not cold.exists())
if any("COLD" in x for x in items):
    cold.touch()
items = [x for x in items if not any(s in x for s in skip)]
if not items:
    sys.exit("classif: every item unscored: timed out")
def p(item):
    a, b = (x.split()[-1] for x in item.split("\\n"))
    return (0.6 if a == "maybe" else 0.9) if a == b else 0.1
print(json.dumps({"items": [{"name": x, "score": p(x)} for x in items]}))
"""


CARDS = {p.stem: json.loads(p.read_text()) for p in (ROOT / "cards").glob("*.json")}
# what a judge carries, as semtrain stores it
CARRIES = {"mild": {"question": "one ticket?", "sure": 0.4, "tested": "found 9 of 10 same pairs"}, "strict": {"close": 1.01}}
CHECKED = []  # what the fake semutilsd was asked to check
ASKED = []  # what the fake Ollama was asked to judge
SWAP = {}   # what the fake Ollama has that the cards do not expect


class Span(socketserver.StreamRequestHandler):
    def handle(self):
        ask = json.loads(self.rfile.readline())
        if "check" in ask:
            CHECKED.append(ask["check"])
            shown = " ".join(x for x, _ in ask["check"])
            self.wfile.write(json.dumps({"error": "OSError in the model"} if "BADCHECK" in shown else
                                        {"names": None if "UNCHECKED" in shown else [not x.startswith("Grafana |") for x, _ in ask["check"]]}).encode() + b"\n")
            return
        text = ask["text"]
        if "BREAK" in text:
            self.wfile.write(b'{"error": "ValueError in the model"}\n')
            return
        found = [[text.find(n), text.find(n) + len(n), label, 0.9] for n, label in NAMES.items()
                 if n in text and label in ask["labels"]]
        self.wfile.write(json.dumps({"spans": found}).encode() + b"\n")


class Embed(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        ask = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/show":
            got = {"model_info": {"general.architecture": "qwen3", **{f"semutils.{k}": v for k, v in CARRIES.get(ask["model"], {}).items()}}}
        elif self.path == "/api/generate":
            ASKED.append(ask)
            a, b = ask["prompt"].split("user\n")[1].split("<|im_end|>")[0].split("\n")
            both = {x.split()[-1] for x in (a, b)}
            p = 0.99 if both == {"twin"} else 0.01 if "alien" in both else 0.5
            top = [{"token": "yes", "logprob": math.log(p)}, {"token": "no", "logprob": math.log(1 - p)}]
            if "mute" in both:   # as a model that was never trained to answer with one word
                top = [{"token": "Line", "logprob": -0.8}, {"token": "The", "logprob": -1.1}, {"token": "Yes", "logprob": -4.6}]
            got = {"logprobs": [{"top_logprobs": top}]}
        elif self.path == "/api/chat":
            got = {"message": {"content": json.dumps({"same": "reworded full", "different": "reworded empty"})}}
        else:
            got = {"embeddings": [[t.count("hot"), 1] for t in ask["input"]]}
        body = json.dumps(got).encode()
        self.send_response(404 if ask["model"] == "missing" else 200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        tags = {m["name"]: m["version"] for c in CARDS.values() for m in c["models"] if m["runner"] == "ollama"}
        body = json.dumps({"models": [{"name": n, "digest": v} for n, v in tags.items() if n != SWAP.get("gone")]
                           + [{"name": n, "digest": "0" * 64} for n in SWAP.get("new", [])]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass


class Runners(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        path = f"{cls.dir.name}/s"
        cls.servers = [socketserver.ThreadingUnixStreamServer(path, Span),
                       http.server.ThreadingHTTPServer(("127.0.0.1", 0), Embed)]
        for s in cls.servers:
            threading.Thread(target=s.serve_forever, daemon=True).start()
        fake = pathlib.Path(cls.dir.name, "bin", "classif")
        fake.parent.mkdir()
        fake.write_text(FAKE_JUDGE)
        fake.chmod(0o755)
        cls.env = {**os.environ, "PATH": f"{fake.parent}:{os.environ['PATH']}", "SEMUTILS_SOCKET": path, "SEMUTILS_NO_START": "1", "SEMUTILS_JUDGE": "small", "PYTHONDONTWRITEBYTECODE": "1",
                   "OLLAMA_HOST": f"127.0.0.1:{cls.servers[1].server_port}"}

    @classmethod
    def tearDownClass(cls):
        for s in cls.servers:
            s.shutdown()
            s.server_close()
        cls.dir.cleanup()

    def sh(self, command, text="", **env):
        data = text if isinstance(text, bytes) else text.encode()
        r = subprocess.run(["bash", "-c", command], input=data, capture_output=True, cwd=ROOT, check=False,
                           env={**self.env, **env}, timeout=30)
        return r.returncode, r.stdout, r.stderr.decode()


class Tools(Runners):
    def test_each_finding_says_who_caught_it(self):
        code, out, _ = self.sh("./pii", "x\nAnna Schmidt, a@example.com, 192.168.1.1\n")
        self.assertEqual((code, out.decode().splitlines()),
                         (0, ["2:1\tperson\tAnna Schmidt\tmodel", "2:15\temail\ta@example.com\tboth",
                              "2:30\tip\t192.168.1.1\trule"]))

    def test_diff_leaves_out_what_both_caught(self):
        out = self.sh("./pii --diff", "Anna Schmidt a@example.com 192.168.1.1\n")[1].decode()
        self.assertNotIn("email", out)
        self.assertEqual(out.count("\n"), 2)

    def test_a_guess_inside_an_exact_match_is_dropped(self):
        out = self.sh("./pii", "4111 1111 1111 1111\n")[1].decode()
        self.assertEqual(out, "1:1\tcard\t4111 1111 1111 1111\trule\n")

    def test_rules_judge_what_the_model_saw_alone(self):
        out = self.sh("./pii", "1234 5678 9012 3456 regex a at b dot de\n")[1].decode()
        self.assertEqual([x.split("\t")[2:] for x in out.splitlines()],
                         [["1234 5678 9012 3456", "disputed"], ["a at b dot de", "model"]])
        self.assertEqual(self.sh("./pii --mask", "1234 5678 9012 3456 regex\n")[1], b"[card] regex\n")

    def test_exit_codes(self):
        self.assertEqual(self.sh("./pii", "nothing here\n")[:2], (1, b""))
        self.assertEqual(self.sh("./pii -q", "Anna Schmidt\n")[:2], (0, b""))
        self.assertEqual(self.sh("./pii /nonexistent")[0], 2)
        self.assertEqual(self.sh("./pii -k nope", "x")[0], 2)
        self.assertEqual(self.sh("./pii", "")[0], 1)

    def test_mask_changes_only_the_findings(self):
        code, out, _ = self.sh("./pii --mask", b"\xff Anna Schmidt\r\n\n030 1234567 end")
        self.assertEqual((code, out), (0, b"\xff [person]\r\n\n[phone] end"))

    def test_masked_text_is_clean(self):
        for text in ("[person] wrote", "see [person], [phone]"):
            self.assertEqual(self.sh("./pii", text)[:2], (1, b""), text)
        self.assertEqual(self.sh("./pii --mask", "[person] Anna Schmidt")[1], b"[person] [person]")
        self.assertEqual(self.sh("./pii", "[person] Anna Schmidt")[1], b"1:10\tperson\tAnna Schmidt\tmodel\n")

    def test_without_the_model_rules_still_print_and_exit_is_2(self):
        for env, text in (({"SEMUTILS_SOCKET": "/nonexistent/s"}, ""), ({}, "BREAK ")):
            code, out, err = self.sh("./pii", text + "a@example.com\n", **env)
            self.assertEqual((code, b"\trule" in out), (2, True))
            self.assertIn("model is not available", err)

    def test_mask_prints_nothing_the_model_has_not_seen(self):
        self.assertEqual(self.sh("./pii --mask", "BREAK Anna Schmidt a@example.com\n")[:2], (2, b""))

    def test_several_files_are_named(self):
        out = self.sh("./pii <(echo Anna Schmidt) <(echo no)")[1].decode()
        self.assertRegex(out, r"^/dev/fd/\d+:1:1\tperson")

    def test_json(self):
        got = json.loads(self.sh("./pii -j", "é Anna Schmidt\n")[1])
        self.assertEqual((got["line"], got["col"], got["text"], got["by"]), (1, 3, "Anna Schmidt", "model"))

    def test_lines_come_out_while_the_input_is_still_open(self):
        p = subprocess.Popen(["./pii"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=ROOT, env=self.env)
        p.stdin.write(b"Anna Schmidt\n")
        p.stdin.flush()
        t = time.monotonic()
        self.assertIn(b"person", p.stdout.readline())
        self.assertLess(time.monotonic() - t, 5)
        p.communicate()

    def test_line_numbers_hold_across_blocks(self):
        out = self.sh("./pii", "filler line\n" * 5000 + "Anna Schmidt\n")[1].decode()
        self.assertEqual(out.split("\t")[0], "5001:1")

    def test_a_long_line_goes_in_windows_and_loses_nothing(self):
        for at in (0, 790, 795, 800, 900, 945, 950, 1600, 9000):
            text = "." * at + "Anna Schmidt" + "." * (9000 - at)
            out = self.sh("./pii", text)[1].decode()
            self.assertEqual(out, f"1:{at + 1}\tperson\tAnna Schmidt\tmodel\n", at)

    def test_a_crash_never_looks_like_nothing_found(self):
        code, _, err = self.sh("""python3 -c 'import shell; shell.run("x", lambda: 1 / 0)'""")
        self.assertEqual((code, "ZeroDivisionError" in err), (2, True))

    def test_a_closed_pipe_is_quiet(self):
        _, out, err = self.sh("yes a@example.com | head -50000 | ./pii --rules | head -1")
        self.assertEqual((out.count(b"\n"), err), (1, ""))

    def test_semsort_orders_and_keeps_lines(self):
        code, out, _ = self.sh("./semsort hot", b"cold\nhot hot \xff\n  hot\n")
        self.assertEqual((code, out), (0, b"hot hot \xff\n  hot\ncold\n"))
        self.assertEqual(self.sh("./semsort -r hot", "cold\nhot\n")[1], b"cold\nhot\n")
        self.assertEqual(self.sh("./semsort hot", "\ncold\n")[1], b"cold\n\n")

    def test_semsort_edges(self):
        self.assertEqual(self.sh("./semsort hot", "")[:2], (0, b""))
        code, out, err = self.sh("./semsort hot", "a\n", OLLAMA_HOST="127.0.0.1:1")
        self.assertEqual((code, out), (2, b""))
        self.assertIn("Ollama does not answer", err)


    def test_semuniq_joins_by_rule_then_by_judge(self):
        text = "disk 1 full\nnet down\ndisk 2 full\n\nvolume is full\n"
        self.assertEqual(self.sh("./semuniq", text)[:2], (0, b"disk 1 full\nnet down\n"))
        self.assertEqual(self.sh("./semuniq -c", text)[1], b"      3 disk 1 full\n      1 net down\n")
        self.assertEqual(self.sh("./semuniq --rules", text)[1], b"disk 1 full\nnet down\nvolume is full\n")
        self.assertEqual(self.sh("./semuniq --diff", text)[1], b"0.90\tdisk 1 full\n\tvolume is full\n")
        self.assertEqual(self.sh("./semuniq --group", text)[1],
                         b"disk 1 full\ndisk 2 full\nvolume is full\n\nnet down\n")
        self.assertEqual(self.sh("./semuniq -d", text)[1], b"disk 1 full\n")
        self.assertEqual(self.sh("./semuniq -u", text)[1], b"net down\n")

    def test_semuniq_keeps_apart_what_the_judge_doubts(self):
        self.assertEqual(self.sh("./semuniq", "a maybe\nb maybe\n")[1], b"a maybe\nb maybe\n")
        self.assertEqual(self.sh("./semuniq -t 0.5", "a maybe\nb maybe\n")[1], b"a maybe\n")

    def test_semuniq_without_a_model_prints_the_rules_groups_and_exits_2(self):
        for env, text in (({}, "BREAK 1\nBREAK 2\nx\n"), ({"OLLAMA_HOST": "127.0.0.1:1"}, "BREAK 1\nBREAK 2\nx\n")):
            code, out, err = self.sh("./semuniq", text, **env)
            self.assertEqual((code, out), (2, b"BREAK 1\nx\n"))
            self.assertRegex(err, "rules only|no answer from classif")

    def test_semuniq_fast_asks_only_the_small_judge(self):
        for text, want in (("BREAK twin\nmy twin\n", b"BREAK twin\n"), ("BREAK alien\nmy alien\n", b"BREAK alien\nmy alien\n"),
                           ("BREAK full\nis full\n", b"BREAK full\nis full\n")):
            self.assertEqual(self.sh("./semuniq --fast", text), (0, want, ""), text)
        self.assertEqual(self.sh("./semuniq --fast -t 0.4", "a full\nis full\n")[1], b"a full\n")

    def test_semuniq_m_uses_the_question_and_the_cutoff_the_judge_carries(self):
        text = "a full\nis full\n"
        ASKED.clear()
        self.assertEqual(self.sh("./semuniq -m mild", text), (0, b"a full\n", ""))
        self.assertEqual({x["model"] for x in ASKED}, {"mild"})
        self.assertIn("system\none ticket?<", ASKED[0]["prompt"])
        self.assertEqual(self.sh("./semuniq -m mild -t 0.6", text)[1], text.encode())
        self.assertEqual(self.sh("./semuniq -m strict -t 0.4", text)[1], text.encode())

    def test_semuniq_m_with_a_judge_that_carries_nothing_is_fast_with_that_judge(self):
        for text in ("a twin\nmy twin\n", "a full\nis full\n"):
            self.assertEqual(self.sh("./semuniq -m plain", text), self.sh("./semuniq --fast", text, SEMUTILS_JUDGE="plain"))
        ASKED.clear()
        self.sh("./semuniq -m plain", "a twin\nmy twin\n")
        self.assertIn(semuniq.QUESTION, ASKED[0]["prompt"])

    def test_semuniq_m_without_that_model_exits_2(self):
        code, out, err = self.sh("./semuniq -m missing", "a twin\nmy twin\n")
        self.assertEqual((code, out), (2, b"a twin\nmy twin\n"))
        self.assertIn("rules only", err)

    def test_semuniq_says_when_a_small_judge_answers_neither_yes_nor_no(self):
        text = "a twin\nmy twin\nis mute\n"
        code, out, err = self.sh("./semuniq -m plain", text)
        self.assertEqual((code, out), (2, b"a twin\nis mute\n"))
        self.assertIn("got no answer from plain", err)
        code, out, err = self.sh("./semuniq -m plain -t 0.4", "a mute\nmy mute\n")
        self.assertEqual((code, out), (2, b"a mute\nmy mute\n"))
        self.assertIn("1 pairs got no answer from plain", err)

    def test_semuniq_fast_without_its_model_exits_2(self):
        code, out, err = self.sh("./semuniq --fast", "a twin\nmy twin\n", SEMUTILS_JUDGE="missing")
        self.assertEqual((code, out), (2, b"a twin\nmy twin\n"))
        self.assertIn("rules only", err)

    def test_semuniq_says_when_the_judge_left_pairs_out(self):
        code, out, err = self.sh("./semuniq", "a full\nis full\nSLOW full\n")
        self.assertEqual((code, out), (2, b"a full\nSLOW full\n"))
        self.assertIn("no answer from classif", err)

    def test_semuniq_asks_again_while_the_judge_loads(self):
        self.assertEqual(self.sh("./semuniq", "COLD full\nis full\n"), (0, b"COLD full\n", ""))

    def test_semuniq_edges(self):
        self.assertEqual(self.sh("./semuniq", "")[:2], (0, b""))
        self.assertEqual(self.sh("./semuniq", b"\xff one\n")[:2], (0, b"\xff one\n"))

    def test_semuniq_template_keeps_numbers_that_are_the_message(self):
        same = semuniq.template
        for a, b in (("job 1 took 3.5s", "job 22 took 4s"), ("at 0x7f3a", "at 0x11"), ("from fe80::1:2:3 ok", "from 2a02:e4c0::7:1 ok"),
                     ("id 94acd46598d9fa3a", "id edf87aff4412deb4")):
            self.assertEqual(same(a), same(b))
        for a, b in (("exit code 0", "exit code 1"), ('GET /" 200 5', 'GET /" 500 5'), ("error -2", "error -13"),
                     ("deadbeef", "facade")):
            self.assertNotEqual(same(a), same(b))


class Check(Runners):
    """The checker reads the people the model found, and drops what is no name."""
    def setUp(self):
        CHECKED.clear()

    def test_what_the_checker_calls_no_name_is_dropped(self):
        self.assertEqual(self.sh("./pii", "Grafana asked Anna Schmidt\n")[1], b"1:15\tperson\tAnna Schmidt\tmodel\n")
        self.assertEqual(self.sh("./pii -q", "Grafana is up\n")[0], 1)
        self.assertEqual(len(self.sh("./pii --no-check", "Grafana asked Anna Schmidt\n")[1].splitlines()), 2)

    def test_mask_hides_it_all_the_same_unless_asked(self):
        self.assertEqual(self.sh("./pii --mask", "Grafana asked Anna Schmidt\n")[1], b"[person] asked [person]\n")
        self.assertEqual(CHECKED, [])
        self.assertEqual(self.sh("./pii --mask --check", "Grafana asked Anna Schmidt\n")[1], b"Grafana asked [person]\n")

    def test_it_reads_the_name_marked_in_its_context(self):
        self.sh("./pii", "we  met\nAnna Schmidt  there\n")
        self.assertEqual(CHECKED, [[["Anna Schmidt | we met [[Anna Schmidt]] there", 0.9]]])

    def test_the_context_reaches_into_the_block_before(self):
        self.sh("./pii", "filler line\n" * 66 + "Anna Schmidt\n")
        self.assertIn("filler line [[Anna Schmidt]]", CHECKED[-1][0][0])

    def test_ask_prints_what_the_checker_would_read(self):
        text = "Grafana asked  Anna Schmidt\n030 1234567 a@example.com\n"
        want = "?\t0.9\t-\tGrafana |  [[Grafana]] asked Anna Schmidt 030 1234567 a@example.com\n"
        code, out, _ = self.sh("./pii --ask", text)
        self.assertEqual((code, out.decode().splitlines(True)[1 - out.startswith(b"?\t0.9\t-\tGraf")]), (0, want))
        self.assertEqual((len(out.splitlines()), CHECKED), (2, []))
        self.assertEqual(self.sh("./pii --ask", "nothing\n")[:2], (1, b""))

    def test_only_names_are_checked(self):
        self.assertEqual(self.sh("./pii", "@anna a@example.com\n")[0], 0)
        self.assertEqual(CHECKED, [])

    def test_without_a_checker_every_name_stays(self):
        self.assertEqual(self.sh("./pii", "Grafana UNCHECKED\n")[:2], (0, b"1:1\tperson\tGrafana\tmodel\n"))

    def test_a_broken_checker_drops_nothing_and_says_so_once(self):
        code, out, err = self.sh("./pii", ("Grafana BADCHECK" + " x" * 400 + "\n") * 2)
        self.assertEqual((code, len(out.splitlines())), (0, 2))
        self.assertEqual(err.count("not checked"), 1)


class Cards(Runners):
    def tearDown(self):
        SWAP.clear()

    def test_each_tool_has_a_card_as_text_and_as_json(self):
        self.assertEqual(set(CARDS), {"pii", "semsort", "semuniq"})
        for tool, card in CARDS.items():
            code, out, err = self.sh(f"./{tool} --card")
            self.assertEqual((code, err), (0, ""), tool)
            self.assertTrue(out.decode().startswith(f"{tool}: {card['does']}"))
            for want in (b"WEAK", b"NOT MEASURED", card["models"][0]["version"][:12].encode()):
                self.assertIn(want, out)
            self.assertEqual(json.loads(self.sh(f"./{tool} --card -j")[1])["measured"], card["measured"])

    def test_the_card_names_the_versions_the_tools_run(self):
        """A new model needs new figures: measure again, then change both."""
        code = {t: (ROOT / t).read_text() for t in ("semutilsd", "semsort", "semuniq")}
        (pii, _), (semsort,), (close, _, fast) = (CARDS[t]["models"] for t in ("pii", "semsort", "semuniq"))
        self.assertIn(f'MODEL = "{pii["name"]}"', code["semutilsd"])
        self.assertIn(f'REVISION = "{pii["version"]}"', code["semutilsd"])
        self.assertIn(f'default="{semsort["name"].removesuffix(":latest")}"', code["semsort"])
        self.assertEqual((close["name"], close["version"]), (semsort["name"], semsort["version"]))
        self.assertIn(f'"{fast["name"]}"', code["semuniq"])

    def test_the_card_says_when_another_model_is_installed(self):
        self.assertNotIn(b"ANOTHER", self.sh("./semsort --card")[1])
        SWAP["gone"] = "embeddinggemma:latest"
        self.assertIn(b"not installed", self.sh("./semsort --card")[1])
        SWAP["new"] = ["embeddinggemma:latest"]
        self.assertIn(b"ANOTHER VERSION", self.sh("./semsort --card")[1])
        self.assertEqual(json.loads(self.sh("./semsort --card -j")[1])["models"][0]["installed"], "other")
        code, out, _ = self.sh("./semsort --card -j", OLLAMA_HOST="127.0.0.1:9")
        self.assertEqual((code, json.loads(out)["models"][0]["installed"]), (0, "unknown"))

    def test_the_card_of_a_judge_says_what_it_carries(self):
        out = self.sh("./semuniq -m mild --card")[1]
        for want in (b"JUDGE mild", b"decides: one ticket?", b"at least 0.40 sure", b"tested: found 9 of 10 same pairs", b"not about this judge"):
            self.assertIn(want, out)
        self.assertEqual(json.loads(self.sh("./semuniq --card -j -m mild")[1])["judge"], {"name": "mild", **CARRIES["mild"]})
        self.assertIn(b"how good it is is not known", self.sh("./semuniq --card -m plain")[1])
        self.assertEqual(self.sh("./semuniq --card -m missing")[0], 2)
        for command in ("./semuniq --card", "./semsort --card -m plain"):
            self.assertNotIn(b"JUDGE", self.sh(command)[1])

    def test_the_card_counts_what_the_rules_find(self):
        found = len(self.sh("./pii --rules examples/mail.txt")[1].splitlines())
        self.assertTrue(CARDS["pii"]["measured"][0]["result"].startswith(f"{found} of "))

    def test_after_two_dashes_card_is_text(self):
        self.assertEqual(self.sh("./semsort -- --card", "a\n"), (0, b"a\n", ""))


class Shell(Runners):
    """What every command owes the shell. A new one joins by a line in COMMANDS."""

    COMMANDS = ("./pii", "./pii --mask", "./semsort hot", "./semuniq", "./sempairs")
    TEXT = b"Anna Schmidt \xff\r\nhot tea\n"

    def test_pipe_file_dash_and_redirect_give_the_same_output(self):
        file = pathlib.Path(self.dir.name, "text")
        file.write_bytes(self.TEXT)
        for c in self.COMMANDS:
            want = self.sh(c, self.TEXT)
            self.assertTrue(want[1])
            for form in (f"{c} {file}", f"{c} < {file}", f"cat {file} | {c} -"):
                self.assertEqual(self.sh(form)[:2], want[:2], form)

    def test_results_on_stdout_and_nothing_on_stderr(self):
        for c in self.COMMANDS:
            self.assertEqual(self.sh(c, self.TEXT)[2], "")

    def test_empty_input_is_no_output_and_no_error(self):
        for c in self.COMMANDS:
            code, out, err = self.sh(c, "")
            self.assertEqual((code == 2, out, err), (False, b"", ""))

    def test_a_missing_file_is_exit_2_and_one_line_on_stderr(self):
        for c in self.COMMANDS:
            code, out, err = self.sh(f"{c} /nonexistent")
            self.assertEqual((code, out, err.count("\n")), (2, b"", 1), err)
            self.assertTrue(err.startswith(c.split()[0][2:] + ": "), err)

    def test_a_bad_flag_is_exit_2(self):
        for c in self.COMMANDS:
            self.assertEqual(self.sh(f"{c} --nope", "x")[0], 2)

    def test_a_reader_that_leaves_early_ends_it_quietly(self):
        for c in self.COMMANDS:
            _, _, err = self.sh(f"yes 'Anna Schmidt hot' | head -3000 | awk '{{print $0, NR}}' | {c} | head -1")
            self.assertEqual(err, "")

    def test_control_c_is_quiet(self):
        # started with &, this test would hand its children an ignored Ctrl-C
        self.addCleanup(signal.signal, signal.SIGINT, signal.signal(signal.SIGINT, signal.default_int_handler))
        for c in self.COMMANDS:
            p = subprocess.Popen(["bash", "-c", f"exec {c}"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, cwd=ROOT, env=self.env)
            time.sleep(0.5)
            p.send_signal(signal.SIGINT)
            out, err = p.communicate(timeout=10)
            self.assertEqual((p.returncode in (130, -2), out, err), (True, b"", b""))

    def test_help_has_an_example_and_the_exit_codes(self):
        for c in self.COMMANDS:
            code, out, _ = self.sh(f"{c} --help")
            self.assertEqual((code, b" | " in out or b" < " in out, b"Exit:" in out), (0, True, True))


class Rules(unittest.TestCase):
    def kinds(self, text):
        return [k for *_, k in rules.find(text, pii.KINDS)]

    def test_checksums_decide(self):
        self.assertEqual(self.kinds("DE89 3704 0044 0532 0130 00"), ["iban"])
        self.assertEqual(self.kinds("DE88 3704 0044 0532 0130 00"), [])
        self.assertEqual(self.kinds("4111-1111-1111-1111"), ["card"])
        self.assertEqual(self.kinds("4111-1111-1111-1112 0000000000000000"), [])

    def test_numbers_that_are_not_personal(self):
        self.assertEqual(self.kinds("1.2.3.4567 v1.2.3 999.1.1.1 2026-12-28T10:00:00 +5 +12"), [])

    def test_guesses_that_cannot_be(self):
        for text, kind in (("94acd46598d9fa3a735cc295105761187f10ef38", "iban"), ("localhost:11434", "ip"), ("1.2.3.4567", "ip"),
                           ("2017", "birthday"), ("fc351b5958b41c8cc560a6aca06337ace2adc711", "iban")):
            self.assertIsNone(rules.judge(text, kind), text)
        for text, kind in (("12. März 1984", "birthday"), ("fe80::1", "ip"), ("10.0.0.1:80", "ip"), ("judge", "person")):
            self.assertEqual(rules.judge(text, kind), "model", text)

    def test_phone_and_email(self):
        self.assertEqual(self.kinds("+49 30 1234567, x+y@mail.example.co.uk."), ["phone", "email"])


if __name__ == "__main__":
    unittest.main()
