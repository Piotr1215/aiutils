# aiutils

Small local models as Unix commands, in the spirit of coreutils and moreutils. Text in, text out, and an exit code.

| Command | What it does | Runner |
| --- | --- | --- |
| `pii` | Finds or masks personal data, with exact rules and a model side by side | `aiutilsd`, [GLiNER2-PII](https://huggingface.co/fastino/gliner2-privacy-filter-PII-multi) on the CPU |
| `suniq` | Groups lines that say the same thing in other words, with `uniq`'s flags | Ollama, then `classif` as judge |
| `ssort` | Sorts lines by closeness to a meaning | Ollama, `embeddinggemma` |

[classif](https://github.com/Piotr1215/classif) is the `test` of the family: one question, one text, one exit code.

```bash
git diff | pii                                    # line:col, kind, text, who caught it
pii --mask < mail.txt | ssort "wants an answer"   # commands chain
pii --diff notes/*.md                             # what only one side caught
journalctl -p err -o cat | suniq -c | sort -rn    # which problems, how often
suniq --diff app.log                              # what rules alone would miss
pii -q draft.md && echo "do not post this"        # exit 0 found, 1 nothing, 2 error
```

## Rules and model

Neither side is enough. In `examples/mail.txt` the rules find 4 of 10 items, the ones with a fixed form. The model adds the names, the street, the local phone number and the birthday. The rules check the model in turn: a guess that cannot be an e-mail address is dropped, and a card number whose checksum fails is `disputed`.

`suniq` works the same way. Rules join lines that differ only in times, ids and numbers. Closeness of meaning picks the pairs worth a question, and `classif` decides each one. Closeness alone cannot: "connection refused" and "wrong password" are close in topic and are different problems. With `--fast` a 0.6B model trained on `classif`'s answers decides instead. It takes 1.3 GB of memory where classif's model takes 8, and it leaves more lines apart. It learned from one machine's private logs, so its weights are not published.

`pii` misses things. Read the text yourself before you publish it.

## Teach suniq

The small judge behind `--fast` is trained on pairs of lines with an answer each, so it can learn another idea of "the same" from yours. The command and its flags stay as they are.

```bash
journalctl --since -2days | suniq-pairs -k 5 > pairs.tsv        # classif answers each pair: same, different or ?
$EDITOR pairs.tsv                                               # the answers are the definition, so correct them
suniq-train my-judge pairs.tsv                                  # learns from them, and shows before and after
journalctl -p err -n 500 | AIUTILS_JUDGE=my-judge suniq --fast -t 0.44 -c   # with the -t that suniq-train printed
```

Few lines of a real log say the same in other words, so for half of the training pairs a local model, `gemma4:e4b`, writes one of the two lines. That is the one place where a command here adds words, and `--no-reword` turns it off. Varied text matters more than many pairs. On one laptop, 1,300 training pairs drawn from 8,000 different lines ranked new pairs almost as well as the 9,300 behind `same-v1`, the judge `--fast` asks by default. The same number drawn from 800 lines did clearly worse, and 350 pairs were too few.

`suniq-pairs -q` puts another question to `classif`, for example whether one support case would cover both tickets. `suniq-train` trains a LoRA add-on of 10 million weights for the 596 million of [Qwen3 0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), and keeps the pass that did best on the check pairs.

The numbers at the end come from pairs kept out of the training. `-k` keeps whole programs out, which is the honest test. They say how often the judge agrees with the answers in the file, so they are as good as those answers. A wrong join hides a problem and a missed one only repeats it, so `suniq-train` also prints a `-t` at which about 2% of the different check pairs join. On other text it can be more: we saw 5%. Use that `-t`: a judge trained on few pairs is seldom sure enough for the default of 0.91.

Look through the training pairs for a word or a form that gives the answer away, such as a date, a program or a customer. If every pair across two customers says `same`, the judge learns that and never reads the problem.

`pairs.tsv` holds your lines, and the model has learned from them. Git ignores `*.tsv` here. Share neither unless you would share the lines.

## Cards

`pii --card` prints what the model and the command around it can do together: versions, licenses, what the command adds, what was measured, what is weak and what nobody measured. `--card -j` prints the same as JSON, for a program that picks a tool. The figures belong to the named model versions. When Ollama has another version, the card says so, and a test fails when a tool's model changes and its card does not.

## Contract

- Input is files or stdin, `-` is stdin. `tail -f log | pii` works.
- Results go to stdout, notes to stderr. Exit 2 means the answer is incomplete.
- A command picks, orders, marks or masks your text. It never adds words of its own.
- Input goes to a socket only you can open, or to the Ollama that `OLLAMA_HOST` names.
- `aiutilsd` starts on first use and exits after an idle minute. `AIUTILS_IDLE` sets the seconds.

## Install

Needs Python 3.12, `uv`, Ollama and [classif](https://github.com/Piotr1215/classif). Then get the two models and link the commands:

```bash
ollama pull embeddinggemma
uvx --from huggingface_hub hf download fastino/gliner2-privacy-filter-PII-multi --revision bb79244e189b0b5ae62b0abe00922b5931800864
ln -s "$PWD/pii" "$PWD/ssort" "$PWD"/suniq* ~/.local/bin/
```

`suniq-pairs` also needs `ollama pull gemma4:e4b`. `suniq-train` needs an NVIDIA card with 4 GB free and `ollama pull qwen3:0.6b`. Its libraries and the model it starts from are fetched on the first run and take 8 GB of disk.

Tests need no model: `python3 -m unittest discover -s tests`
