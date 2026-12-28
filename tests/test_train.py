"""suniq-pairs with fake runners, and what of suniq-train needs no graphics card."""
import collections
import math
import pathlib
import random
import sys
import tempfile
import unittest
from importlib.machinery import SourceFileLoader

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from test_tools import Runners

pairs = SourceFileLoader("suniq_pairs", str(ROOT / "suniq-pairs")).load_module()
train = SourceFileLoader("suniq_train", str(ROOT / "suniq-train")).load_module()
HEAD = "answer\tp\tset\tfrom\tline A\tline B\n"


class Pairs(Runners):
    def rows(self, command, text):
        code, out, err = self.sh(command, text)
        lines = out.decode().splitlines()
        self.assertEqual(lines[0] + "\n", HEAD)
        return code, [x.split("\t") for x in lines[1:]], err

    def test_each_pair_has_classifs_answer(self):
        text = "".join(f"a{'x' * n} full\nb{'x' * n} empty\n" for n in range(20))
        code, rows, err = self.rows("./suniq-pairs --no-reword", text)
        self.assertEqual((code, err, {len(r) for r in rows}), (0, "", {6}))
        for answer, p, _, _, a, b in rows:
            want = ("same", "0.90") if a.split()[-1] == b.split()[-1] else ("different", "0.10")
            self.assertEqual((answer, p), want)
        self.assertEqual({r[2] for r in rows}, {"train", "check", "test"})

    def test_what_classif_doubts_is_left_to_the_reader(self):
        _, rows, _ = self.rows("./suniq-pairs --no-reword", "".join(f"a{'x' * n} maybe\n" for n in range(9)))
        self.assertEqual({(r[0], r[1]) for r in rows}, {("?", "0.60")})

    def test_a_pair_without_an_answer_is_exit_2(self):
        code, rows, err = self.rows("./suniq-pairs --no-reword", "".join(f"a{'x' * n} full\nSLOW{'x' * n} full\n" for n in range(9)))
        slow = {(r[0], r[1]) for r in rows if "SLOW" in r[4] + r[5]}
        self.assertEqual((code, slow, {(r[0], r[1]) for r in rows} - slow), (2, {("?", "")}, {("same", "0.90")}))
        self.assertIn("no answer from classif", err)
        self.assertEqual(self.sh("./suniq-pairs", "BREAK a\nBREAK b\nBREAK c\nBREAK d\nBREAK e\nBREAK f\nBREAK g\nBREAK h\nBREAK i\n")[0], 2)

    def test_the_question_reaches_classif(self):
        fake = pathlib.Path(self.dir.name, "asks")
        fake.mkdir()
        (fake / "classif").write_text(f'#!/bin/sh\necho "$3" > {fake}/question\nexit 1\n')
        (fake / "classif").chmod(0o755)
        self.sh(f"PATH={fake}:$PATH ./suniq-pairs -q 'one case?'", "".join(f"a{'x' * n} full\n" for n in range(9)))
        self.assertEqual((fake / "question").read_text(), "one case?\n")

    def test_reworded_lines_are_for_training_only(self):
        text = "".join(f"a{'x' * n} full\n" for n in range(40))
        code, rows, _ = self.rows("./suniq-pairs -n 100", text)
        new = [r for r in rows if "reworded" in r[4] + r[5]]
        self.assertEqual((code, len(new), {r[2] for r in new}, {r[2] for r in rows}), (0, 46, {"train"}, {"train", "check", "test"}))
        self.assertEqual({r[0] for r in new}, {"same", "different"})
        self.assertEqual(len(self.rows("./suniq-pairs", "one full\n")[1]), 2 * pairs.TAKES)
        self.assertEqual(self.sh("./suniq-pairs --reword missing", text)[0], 2)

    def test_a_reworded_line_looks_like_the_others(self):
        text = "".join(f"Dec 28 17:00:{n} host p{n % 8}[{n}]: a{'x' * n} full\n" for n in range(10, 60))
        for _, _, _, at, a, b in self.rows("./suniq-pairs -k 5", text)[1]:
            for x in (a, b):
                self.assertRegex(x, r"^Dec 28 17:00:\d\d host p\d\[\d+\]: \S+ \S+$")
            if "reworded" in a + b:
                self.assertIn(f" {at}[", a)
                self.assertIn(f" {at}[", b)

    def test_no_pair_is_exit_1(self):
        self.assertEqual(self.sh("./suniq-pairs --no-reword", "one line\n")[:2], (1, HEAD.encode()))
        self.assertEqual(self.sh("./suniq-pairs", "")[:2], (1, b""))


class HoldBack(unittest.TestCase):
    def split(self, sizes):
        rows = [(f"{name} line {n}", name) for name, size in sizes.items() for n in range(size)]
        out = pairs.hold_back(rows, random.Random(7))
        self.assertEqual(sorted(x for r in out.values() for x, _ in r), sorted(x for x, _ in rows))
        return out

    def test_a_program_is_in_one_set_only(self):
        for sizes in ({f"p{n}": n + 1 for n in range(40)}, {"big": 700, **{f"p{n}": 30 for n in range(10)}}, dict.fromkeys("abcde", 100)):
            out = self.split(sizes)
            at = {s: {name for _, name in rows} for s, rows in out.items()}
            self.assertFalse(at["test"] & at["train"] or at["check"] & at["train"] or at["test"] & at["check"])
            self.assertGreater(len(out["train"]), sum(sizes.values()) / 2)

    def test_a_chatty_program_does_not_crowd_out_the_others(self):
        rows = [(f"big disk nearly full {n}", "big") for n in range(9000)] + [(f"small disk nearly full {n}", "small") for n in range(50)]
        self.assertEqual(collections.Counter(at for _, at in pairs.sample(rows, 0, random.Random(1))), {"big": pairs.EACH, "small": 50})
        self.assertEqual(len(pairs.sample([(f"disk nearly full {n}", "-") for n in range(9000)], 0, random.Random(1))), pairs.LINES)

    def test_lines_with_few_words_stay_out_only_when_there_are_enough(self):
        few, many = [("host x: 0x1f", "x")] * 9, [("host y: disk nearly full", f"y{n}") for n in range(pairs.LINES)]
        self.assertEqual(len(pairs.sample(few, 2, random.Random(1))), 9)
        self.assertEqual({x for x, _ in pairs.sample(few + many, 2, random.Random(1))}, {many[0][0]})

    def test_too_few_programs_fall_back_to_lines_and_say_so(self):
        for sizes in ({"a": 50, "b": 50}, {"-": 100}):
            out = self.split(sizes)
            self.assertEqual([len(out[s]) for s in ("test", "check", "train")], [18, 12, 70])
            self.assertEqual({at for rows in out.values() for _, at in rows}, {"-"})

    def test_a_program_is_named_without_its_pid(self):
        with tempfile.NamedTemporaryFile("w", suffix=".log") as f:
            f.write("Dec 28 17:00:01 host sshd[12]: a b\nDec 28 17:00:01 host cron: a c\nshort\n")
            f.flush()
            self.assertEqual([at for _, at in pairs.sources([f.name], 5)], ["sshd", "cron", "-"])


class Train(unittest.TestCase):
    def read(self, text):
        with tempfile.NamedTemporaryFile("w", suffix=".tsv") as f:
            f.write(HEAD + text)
            f.flush()
            return train.read(f.name)

    def test_only_answered_pairs_are_read(self):
        text = "".join(f"{answer}\t\t{s}\tsshd\ta\tb\n" for s in ("train", "check", "test") for answer in ("same", "different", "?"))
        sets, whole = self.read(text)
        self.assertEqual((dict(sets), whole), ({s: [("a", "b", True), ("a", "b", False)] for s in ("train", "check", "test")}, True))
        self.assertFalse(self.read(text.replace("sshd", "-"))[1])

    def test_a_line_it_cannot_read_is_named(self):
        for text, want in (("sam\t\ttrain\t-\ta\tb\n", ":2: want answer"), ("same\t\ttrain\ta\tb\n", ":2: want answer"),
                           ("same\t\ttrain\t-\ta\tb\n", "no pair in train says different")):
            with self.assertRaisesRegex(RuntimeError, want):
                self.read(text)

    def test_the_usual_cutoff_stays_while_it_finds_two_thirds(self):
        sure, no = train.suniq.SURE, [(0.01, False)] * 100
        self.assertEqual(train.advice([(sure, True)] * 7 + [(0.5, True)] * 3 + no), sure)
        self.assertLess(train.advice([(sure, True)] * 6 + [(0.5, True)] * 4 + no), sure)
        self.assertGreater(train.advice([(1, True)] * 9 + [(sure, False)] * 5 + no), sure)

    def test_the_package_has_all_suniq_needs_and_how_the_judge_did(self):
        got = train.package(0.62, (9, 10, 1, 40), 5000, whole=True)
        self.assertLessEqual(set(train.suniq.PACKAGE), set(got))
        self.assertEqual((got["sure"], got["question"]), (0.62, train.suniq.QUESTION))
        self.assertEqual((got["tested"], got["learned_from"]), ("found 9 of 10 same pairs, joined 1 of 40 different ones", "5000 pairs"))
        self.assertNotEqual(got["test_lines"], train.package(0.62, (9, 10, 1, 40), 5000, whole=False)["test_lines"])
        self.assertEqual({type(v) for v in got.values()}, {str, float})

    def test_both_answers_count_the_same(self):
        rows = [("a", "b", True)] * 10 + [("a", "c", False)] * 40
        no, yes = train.shares(rows)
        self.assertAlmostEqual(yes * 10, no * 40)
        self.assertAlmostEqual(yes * 10 + no * 40, len(rows))

    def test_the_cutoff_joins_at_most_the_share_allowed(self):
        scored = [(n / 100, False) for n in range(100)] + [(0.9, True)]
        self.assertEqual(train.cutoff(scored, 0.05), 0.95)
        self.assertEqual(train.cutoff([(0.1, False), (0.9, True)]), 0.11)
        self.assertEqual(train.cutoff([(1.0, False)]), 0.99)
        self.assertEqual(train.counts([(0.9, True), (0.2, True), (0.95, False), (0.1, False)], 0.9), (1, 2, 1, 2))

    def test_batches_lose_nothing_and_pad_little(self):
        rows = [("a" * n, "b", True) for n in range(100)]
        out = train.batches(rows, random.Random(1))
        self.assertEqual(sorted(r for b in out for r in b), sorted(rows))
        self.assertLessEqual(max(len(b[-1][0]) - len(b[0][0]) for b in out), train.BATCH)
        self.assertEqual(math.ceil(len(rows) / train.BATCH), len(out))


if __name__ == "__main__":
    unittest.main()
