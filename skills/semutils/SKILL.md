---
name: semutils
description: >-
  Small local models as shell commands. Use before you read a long log or
  list, to find lines by meaning, to get a yes or no about a text, or to
  mask personal data.
---
```bash
semuniq -c app.log | sort -rn               # which problems, how often
semsort "a payment failed" app.log | head   # the lines closest to a meaning
classif "Is this a bug fix?" < fix.diff     # yes or no, and an exit code
pii --mask mail.txt                         # the text without the people
```

Each command reads files or stdin. All but `classif` print the text they were given, so they chain with `grep`, `head` and each other. When you know the exact word, use `grep`.

## Long logs

Do not read the file. Start with `semuniq --rules -c app.log | sort -rn`. It takes a second, needs no model, and joins lines that differ only in times, ids and numbers.

Drop the routine lines with `grep -v`, then run `semuniq -c` on the rest. Now a model also joins lines that say the same in other words, and each group prints its first line. The time grows with the number of different lines the first step leaves: 1,500 took ten minutes on a laptop, so keep it to a few hundred.

- Read the end of the sorted list too. A problem that happened once can be the worst one.
- One problem can still be in two groups. Add their counts.
- Look at the original lines with `grep` before you act on them.

## Labels

`sempairs` writes pairs of lines to a file, and `semtrain` teaches a small model from them what counts as the same. You can answer the pairs that still say `?`:

```bash
semlabel -l pairs.tsv | head -50                          # line number, answer, line A, line B
printf '14 same\n31 different\n' | semlabel -s pairs.tsv   # by line number, saved in the file
```

- Ask the person for the rule first, in one sentence, such as "same when one fix solves both". The model learns whatever the answers say, so do not make up a rule.
- A word like "topic" can be read narrowly or widely, and that changes many answers. Before you label the rest, show the person two or three pairs that depend on it, and ask.
- Read each pair and answer it by the rule. Do not answer with a script that matches words.
- When the rule does not settle a pair, leave the `?` and show the person those pairs. `semtrain` skips them.
- At the end, ask the person to check with `semlabel -a pairs.tsv`. It shows one pair at a time and needs a terminal, so you cannot run it.

## Results

| Command | 0 | 1 | 2 |
| --- | --- | --- | --- |
| `semuniq`, `semsort` | done | | error or incomplete |
| `semlabel` | done | no pair is open | error, nothing changed |
| `classif` | yes | no, or it cannot tell | no answer |
| `pii` | found something | found nothing | error or incomplete |

- Exit 2 is not an answer. The reason is on stderr.
- `semsort` always puts something first, even when nothing fits.
- `classif -p "question"` prints its input when the answer is yes and nothing when it is no.
- `pii` misses a name now and then. Exit 1 does not prove that a text is clean.
- With a checker installed, `pii` drops product and project names it took for people. `--no-check` shows them all, and `--mask` hides them all unless you add `--check`.
- `pii --ask FILE > names.tsv`, then `semlabel` and `piitrain names.tsv`, teach the checker which names in the user's text are people. `semlabel -l` and `-s` let you answer as a program. The copy has learned from that text: never upload it.
- `semuniq --card`, `semsort --card` and `pii --card` print what was measured and where each is weak.

## Privacy

The commands send nothing off this machine, unless `OLLAMA_HOST` or `CLASSIF_HOSTS` names another one. What they print does leave it when you read it and your model runs elsewhere. When the text can hold personal data, end the pipe with `pii --mask`.
