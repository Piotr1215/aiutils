"""semlabel on a file and on a terminal of its own. Needs no model."""
import os
import pathlib
import pty
import select
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from importlib.machinery import SourceFileLoader

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
train = SourceFileLoader("semtrain", str(ROOT / "semtrain")).load_module()
HEAD = "answer\tp\tset\tfrom\tline A\tline B\n"
ROWS = ["?\t0.43\ttrain\t-\tdisk full on a\tquota exceeded on a",
        "different\t0.01\ttrain\t-\tlogin failed\tdisk full on a",
        "?\t\tcheck\tcron\tjob late\t\033[2Jjob \"slow\"",
        "same\t0.93\ttest\t-\tdb down\tdb unreachable"]


class Runs(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.file = pathlib.Path(self.dir.name, "pairs.tsv")
        self.file.write_text(HEAD + "\n".join(ROWS) + "\n")

    def run_(self, *args, text=""):
        p = subprocess.run([ROOT / "semlabel", *args, self.file], input=text.encode(), capture_output=True, timeout=20)
        return p.returncode, p.stdout.decode(), p.stderr.decode()

    def answers(self):
        return [x.split("\t")[0] for x in self.file.read_text().splitlines()[1:]]

    def typed(self, keys, *args, end=None):
        """(exit code, screen) after typing the keys, each once the screen has settled."""
        pid, fd = pty.fork()
        if pid == 0:
            signal.signal(signal.SIGINT, signal.SIG_DFL)   # started with &, the tests would hand on an ignored Ctrl-C
            os.execv(ROOT / "semlabel", ["semlabel", *args, str(self.file)])
        out = b""

        def settle(wait):
            nonlocal out
            while select.select([fd], [], [], wait)[0]:
                try:
                    got = os.read(fd, 65536)
                except OSError:   # Linux says so when the other side is gone
                    return
                if not got:
                    return
                out += got
                wait = 0.1
        for k in keys:
            settle(5)
            os.write(fd, k.encode())
        settle(5)
        if end:
            os.kill(pid, end)
            settle(5)
        for _ in range(100):
            done, status = os.waitpid(pid, os.WNOHANG)
            if done:
                break
            time.sleep(0.05)
        else:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            self.fail(f"still running: {out!r}")
        os.close(fd)
        return os.waitstatus_to_exitcode(status), out.decode()


class Label(Runs):
    def test_list_has_the_open_pairs_with_their_line_in_the_file(self):
        code, out, err = self.run_("-l")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual([x.split("\t")[:3] for x in out.splitlines()], [["2", "?", "disk full on a"], ["4", "?", "job late"]])
        self.assertEqual(len(self.run_("-l", "-a")[1].splitlines()), 4)

    def test_set_changes_the_answer_and_nothing_else(self):
        self.file.chmod(0o600)
        self.assertEqual(self.run_("-s", text="2 same\n5\tdifferent\n"), (0, "2 answered, 1 open\n", ""))
        want = [ROWS[0].replace("?", "same", 1), ROWS[1], ROWS[2], ROWS[3].replace("same", "different", 1)]
        self.assertEqual(self.file.read_text(), HEAD + "\n".join(want) + "\n")
        self.assertEqual(self.file.stat().st_mode & 0o777, 0o600)
        self.assertEqual(os.listdir(self.dir.name), ["pairs.tsv"])

    def test_what_list_prints_can_be_answered_and_sent_back(self):
        listed = self.run_("-l")[1]
        self.assertEqual(self.run_("-s", text=listed.replace("?", "same"))[:2], (0, "2 answered, 0 open\n"))
        self.assertEqual(self.answers(), ["same", "different", "same", "same"])
        self.assertEqual(self.run_("-l"), (1, "", ""))

    def test_one_bad_answer_changes_nothing(self):
        before = self.file.read_bytes()
        for bad in ("2 maybe", "1 same", "99 same", "x same", "2", "2 same\n2 different", "2 same because", "2\tsame\tother line\tquota exceeded on a"):
            code, out, err = self.run_("-s", text=f"4 same\n{bad}\n")
            self.assertEqual((code, out, err.count("\n"), self.file.read_bytes() == before), (2, "", 1, True), bad)

    def test_a_link_stays_a_link(self):
        real = self.file.rename(self.file.with_name("real.tsv"))
        self.file.symlink_to(real.name)
        self.run_("-s", text="2 same")
        self.assertTrue(self.file.is_symlink())
        self.assertEqual(self.answers()[0], "same")

    def test_a_file_that_is_not_from_sempairs_is_exit_2(self):
        self.file.write_text("one\ttwo\n")
        code, out, err = self.run_("-l")
        self.assertEqual((code, out, "pairs.tsv:1: want answer" in err), (2, "", True))
        self.file.unlink()
        self.assertEqual(self.run_("-l")[0], 2)

    def test_without_a_terminal_it_says_what_to_use(self):
        code, _, err = self.run_()
        self.assertEqual((code, "-l" in err and "-s" in err), (2, True))

    def test_keys_answer_skip_and_go_back(self):
        code, out = self.typed("sd")
        self.assertEqual((code, self.answers()), (0, ["same", "different", "different", "same"]))
        self.assertIn("2 answered, 0 open", out)

    def test_keys_typed_ahead_are_not_lost(self):
        self.assertEqual((self.typed(["sd"])[0], self.answers()), (0, ["same", "different", "different", "same"]))

    def test_back_corrects_the_last_answer(self):
        code, _ = self.typed(["s", "u", "d", " "])
        self.assertEqual((code, self.answers()), (0, ["different", "different", "?", "same"]))

    def test_all_shows_the_answered_ones_and_can_open_one(self):
        code, _ = self.typed([" ", "?", "q"], "-a")
        self.assertEqual((code, self.answers()), (0, ["?", "?", "?", "same"]))

    def test_other_keys_do_nothing(self):
        code, _ = self.typed(["x", "\033[D", "s", "q"])
        self.assertEqual((code, self.answers()), (0, ["same", "different", "?", "same"]))

    def test_control_c_keeps_what_was_answered(self):
        code, _ = self.typed(["s"], end=signal.SIGINT)
        self.assertEqual((code, self.answers()[0]), (130, "same"))

    def test_a_line_cannot_send_codes_to_the_terminal(self):
        _, out = self.typed([" ", "q"])
        self.assertEqual(out.count("\033[2J"), 2)   # one for each screen, none from the pair
        self.assertIn("·[2Jjob", out)

    def test_a_long_line_is_folded_and_whole(self):
        words = [f"word{n}" for n in range(60)]
        self.file.write_text(HEAD + f"?\t0.50\ttrain\t-\t{' '.join(words)}\tb\n")
        _, out = self.typed(["q"])
        self.assertLessEqual(max(map(len, out.splitlines())), 100)
        self.assertEqual([w for w in out.split() if w.startswith("word")], words)

    def test_semtrain_reads_the_result(self):
        self.file.write_text(HEAD + "".join(f"?\t0.50\t{s}\t-\ta {s} {w}\tb\n" for s in ("train", "check", "test") for w in ("x", "y")))
        self.run_("-s", text="2 same\n3 different\n4 same\n5 different\n6 same\n7 different\n")
        sets, _ = train.read(self.file)
        self.assertEqual({s: [same for *_, same in rows] for s, rows in sets.items()}, {s: [True, False] for s in ("train", "check", "test")})


class Names(Runs):
    """The same on a file from pii --ask, with one name on a line."""
    def setUp(self):
        super().setUp()
        self.file.write_text("answer\tp\tfile\tcontext\n?\t0.9\ta.md\tAnna | met [[Anna]] there\n?\t0.7\ta.md\tArgo | run [[Argo]] now\n")

    def test_keys(self):
        code, screen = self.typed("no")
        self.assertEqual((code, self.answers()), (0, ["name", "other"]))
        self.assertIn("met [[Anna]] there", screen)
        self.assertIn("n name   o other", screen)

    def test_list_and_set(self):
        out = self.run_("-l")[1]
        self.assertEqual(out.splitlines()[0], "2\t?\tAnna | met [[Anna]] there")
        self.assertEqual(self.run_("-s", text=out.replace("?", "name"))[:2], (0, "2 answered, 0 open\n"))
        self.assertEqual(self.run_("-s", text="3 other\n")[0], 0)
        self.assertEqual(self.answers(), ["name", "other"])

    def test_answers_of_pairs_are_refused(self):
        code, _, err = self.run_("-s", text="2 same\n")
        self.assertEqual((code, self.answers()), (2, ["?", "?"]))
        self.assertIn("name, other or ?", err)


if __name__ == "__main__":
    unittest.main()
