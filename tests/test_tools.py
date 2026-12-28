"""The commands as a shell sees them, with fake runners in place of the models."""
import http.server
import json
import os
import pathlib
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
NAMES = {"Anna Schmidt": "person", "030 1234567": "phone_number", "a@example.com": "email", "4111": "phone_number",
         "1234 5678 9012 3456": "payment_card", "regex": "email", "a at b dot de": "email"}


class Span(socketserver.StreamRequestHandler):
    def handle(self):
        ask = json.loads(self.rfile.readline())
        text = ask["text"]
        if "BREAK" in text:
            self.wfile.write(b'{"error": "ValueError in the model"}\n')
            return
        found = [[text.find(n), text.find(n) + len(n), label, 0.9] for n, label in NAMES.items()
                 if n in text and label in ask["labels"]]
        self.wfile.write(json.dumps({"spans": found}).encode() + b"\n")


class Embed(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        texts = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["input"]
        body = json.dumps({"embeddings": [[t.count("hot"), 1] for t in texts]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass


class Tools(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        path = f"{cls.dir.name}/s"
        cls.servers = [socketserver.ThreadingUnixStreamServer(path, Span),
                       http.server.ThreadingHTTPServer(("127.0.0.1", 0), Embed)]
        for s in cls.servers:
            threading.Thread(target=s.serve_forever, daemon=True).start()
        cls.env = {**os.environ, "AIUTILS_SOCKET": path, "AIUTILS_NO_START": "1", "PYTHONDONTWRITEBYTECODE": "1",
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

    def test_without_the_model_rules_still_print_and_exit_is_2(self):
        for env, text in (({"AIUTILS_SOCKET": "/nonexistent/s"}, ""), ({}, "BREAK ")):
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

    def test_ssort_orders_and_keeps_lines(self):
        code, out, _ = self.sh("./ssort hot", b"cold\nhot hot \xff\n  hot\n")
        self.assertEqual((code, out), (0, b"hot hot \xff\n  hot\ncold\n"))
        self.assertEqual(self.sh("./ssort -r hot", "cold\nhot\n")[1], b"cold\nhot\n")
        self.assertEqual(self.sh("./ssort hot", "\ncold\n")[1], b"cold\n\n")

    def test_ssort_edges(self):
        self.assertEqual(self.sh("./ssort hot", "")[:2], (0, b""))
        code, out, err = self.sh("./ssort hot", "a\n", OLLAMA_HOST="127.0.0.1:1")
        self.assertEqual((code, out), (2, b""))
        self.assertIn("Ollama does not answer", err)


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
        for text, kind in (("94acd46598d9fa3a735cc295105761187f10ef38", "iban"), ("localhost:11434", "ip"),
                           ("2017", "birthday"), ("fc351b5958b41c8cc560a6aca06337ace2adc711", "iban")):
            self.assertIsNone(rules.judge(text, kind), text)
        for text, kind in (("12. März 1984", "birthday"), ("fe80::1", "ip"), ("judge", "person")):
            self.assertEqual(rules.judge(text, kind), "model", text)

    def test_phone_and_email(self):
        self.assertEqual(self.kinds("+49 30 1234567, x+y@mail.example.co.uk."), ["phone", "email"])


if __name__ == "__main__":
    unittest.main()
