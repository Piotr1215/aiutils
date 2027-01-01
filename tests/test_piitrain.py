"""The parts of piitrain that need no model."""
import pathlib
import sys
import tempfile
import unittest
from importlib.machinery import SourceFileLoader

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
train = SourceFileLoader("piitrain", str(ROOT / "piitrain")).load_module()


def rows(files, each=10):
    return [(f"x{f}{i}", 0.9, i % 2 == 0, f"f{f}") for f in range(files) for i in range(each)]


class Train(unittest.TestCase):
    def test_no_file_is_on_both_sides(self):
        learn, test = train.split(rows(12))
        self.assertFalse({r[3] for r in learn} & {r[3] for r in test})
        self.assertEqual(len(learn) + len(test), 120)
        self.assertGreaterEqual(len(test), 40)

    def test_one_file_is_split_by_line(self):
        learn, test = train.split(rows(1, 120))
        self.assertEqual((len(learn), len(test)), (80, 40))

    def test_too_few_answers_are_refused(self):
        with self.assertRaisesRegex(RuntimeError, "too few answers"):
            train.split(rows(4))

    def test_the_cutoff_only_goes_down(self):
        sure = [(5.0, True)] * 50 + [(-5.0, False)] * 50
        self.assertEqual(train.cutoff(sure, -1.9), -1.9)
        self.assertEqual(train.cutoff([(-3.0, True)] * 5 + sure, -1.9), -3.0)

    def test_open_lines_are_left_out_and_bad_ones_named(self):
        with tempfile.TemporaryDirectory() as d:
            f = pathlib.Path(d, "n.tsv")
            f.write_text("answer\tp\tfile\tcontext\nname\t0.9\ta\tAnna | [[Anna]]\n?\t0.9\ta\tx\nother\t0.6\tb\tArgo | [[Argo]]\n")
            self.assertEqual(train.read(f), [("Anna | [[Anna]]", 0.9, True, "a"), ("Argo | [[Argo]]", 0.6, False, "b")])
            f.write_text("?\t0.9\ta\tx\n")
            with self.assertRaisesRegex(RuntimeError, "no line has an answer"):
                train.read(f)
            f.write_text("same\t0.9\ta\tx\n")
            with self.assertRaisesRegex(RuntimeError, ":1: want answer"):
                train.read(f)


if __name__ == "__main__":
    unittest.main()
