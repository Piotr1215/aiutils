# semutils

Small local models as Unix commands, in the spirit of coreutils and moreutils. Text in, text out, and an exit code.

| Command | What it does | Runner |
| --- | --- | --- |
| `pii` | Finds or masks personal data, with exact rules and a model side by side | `semutilsd`, [GLiNER2-PII](https://huggingface.co/fastino/gliner2-privacy-filter-PII-multi) on the CPU |
| `semuniq` | Groups lines that say the same thing in other words, with `uniq`'s flags | Ollama, then `classif` as judge |
| `semsort` | Sorts lines by closeness to a meaning | Ollama, `embeddinggemma` |

[classif](https://github.com/Piotr1215/classif) is the `test` of the family: one question, one text, one exit code.

```bash
git diff | pii                                      # line:col, kind, text, who caught it
pii --mask < mail.txt | semsort "wants an answer"   # commands chain
pii --diff notes/*.md                               # what only one side caught
journalctl -p err -o cat | semuniq -c | sort -rn    # which problems, how often
semuniq --diff app.log                              # what rules alone would miss
pii -q draft.md && echo "do not post this"          # exit 0 found, 1 nothing, 2 error
```

## Rules and model

Neither side is enough. In `examples/mail.txt` the rules find 4 of 10 items, the ones with a fixed form. The model adds the names, the street, the local phone number and the birthday. The rules check the model in turn: a guess that cannot be an e-mail address is dropped, and a card number whose checksum fails is `disputed`.

`semuniq` works the same way. Rules join lines that differ only in times, ids and numbers. Closeness of meaning picks the pairs worth a question, and `classif` decides each one. Closeness alone cannot: "connection refused" and "wrong password" are close in topic and are different problems. With `--fast` a 0.6B model trained on `classif`'s answers decides instead. It takes 1.3 GB of memory where classif's model takes 8, and it leaves more lines apart. It learned from one machine's private logs, so its weights are not published.

`pii` misses things. Read the text yourself before you publish it.

## The checker

The model behind `pii` takes `leader`, `argocd` and `CLAUDE.md` for people. A checker, a second model of 150M parameters, reads each name in its context and drops what is none. In 75 files of two projects and a notes folder, 659 people became 114, and one real name was among the dropped ones. On 358 findings answered by hand it kept 137 of 139 names and dropped 183 of 219 wrong ones.

It can only drop, so it finds no name the first model missed. On open test sets that one spots 89 to 93% of the names. `--mask` leaves the checker out, because there a lost name costs more than a word hidden for nothing. `--mask --check` brings it in, and `--no-check` leaves it out everywhere.

Its weights are not published yet. `pii` uses the checker in `~/.local/share/semutils/checker` and works without one.

Your text has names and products of its own, so teach it yours:

```bash
pii --ask notes/*.md | shuf -n 300 > names.tsv   # the guesses, each in its context
semlabel names.tsv                               # you answer: a name or not, one key each
piitrain names.tsv                               # learns from it, and shows before and after
```

On one laptop, 541 answers from notes, mail and commits took 20 seconds to learn. On 271 others, from sources it had not read, 5 wrong names were left where the checker had left 26, and it kept 143 of 145 names instead of 144. It fits the text it learned from: on novels, tweets and news the copy drops more wrong names and loses 1 or 2 more real ones in a hundred. With 100 answers the gain was smaller and still there in five splits of five. Your copy goes to `checker-own`. Remove that folder to go back. It has learned from your text, so share it only if you would share the text.

## Teach semuniq

The small judge behind `--fast` is trained on pairs of lines with an answer each, so it can learn another idea of "the same" from yours. The command and its flags stay as they are.

```bash
journalctl --since -14days | sempairs -k 5 > pairs.tsv   # classif answers each pair: same, different or ?
semlabel pairs.tsv                                       # you answer the open ones, one key each
semtrain my-judge pairs.tsv                              # learns from them, and shows before and after
journalctl -p err -n 500 | semuniq -m my-judge -c
```

`my-judge` is a name you make up. `semtrain` learns from `pairs.tsv` and saves a new model under that name in Ollama, and `semuniq -m` uses it.

The name is all you need. `semtrain` stores the rest inside the Ollama model: the question, the cutoff that fits this judge, the embedding model that picks the pairs, and how it did on the test. `ollama cp` copies all of it, and `semuniq -m my-judge --card` prints it.

On a laptop with a 12 GB card, 11,000 pairs took about an hour to make and 15 minutes to learn. Nothing leaves the machine.

### The examples

`sempairs` picks pairs that are close in meaning, the ones `semuniq` would ask about. From a small log:

| answer | p | line A | line B |
|---|---|---|---|
| same | 0.93 | worker postgres db-1 unreachable, giving up after 5 attempts | worker could not connect to postgres on db-1 |
| different | 0.01 | api password authentication failed for db user app | worker could not connect to postgres on db-1 |
| ? | 0.43 | backup no space left on device | backup write /var/backups/db-1.tar: disk quota exceeded |

`p` is how sure `classif` is of a yes. Pairs with a `?` stay out of the training until you answer them. Put your own answer wherever you disagree, because the judge learns the answers and nothing else.

`semlabel pairs.tsv` shows the open pairs one at a time and saves each answer at once, so you can stop and go on later. `-a` shows the answered ones too:

```
pair 1 of 1, pairs.tsv line 2

A   02:15 backup no space left on device

B   02:16 backup write /var/backups/db-1.tar: disk quota exceeded

now: ?   classif's yes: 0.43

s same   d different   ? leave out   space next   u back   q quit
```

A program or an agent answers by line number: `semlabel -l pairs.tsv` lists the open pairs, and `echo "2 different" | semlabel -s pairs.tsv` sets one. The file is plain text with tabs, so an editor works as well. The skill below tells an agent how to label: ask for the rule, read each pair, and leave open what the rule does not settle.

`sempairs -q` asks another question, for example whether one support case would cover both tickets.

Few lines of a real log say the same in other words, so for two thirds of the training pairs a local model, `gemma4:e4b`, writes one of the two lines. That is the one place where a command here adds words, and `--no-reword` turns it off.

### The training

`semtrain` leaves the 596 million weights of [Qwen3 0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) as they are and trains a LoRA add-on of 10 million. Then it merges the two and gives the result to Ollama. The answer is one token, yes or no, and only that token is trained.

The test comes from pairs kept out of the training. With `-k` those are whole programs, so the judge meets lines of programs it never saw. A second set, also kept out, helps to pick the cutoff. The numbers say how often the judge agrees with the answers in the file, so they are as good as those answers.

A wrong join hides a problem and a missed one only repeats a line. So the usual cutoff, 0.91, stays unless the judge finds far too little with it. Then the judge gets another one, at which about 2% of the different check pairs join. `-t` overrides both.

### What makes a good judge

All judges below were tested on the same pairs, from programs none of them was trained on: 147 that say the same and 958 that do not, at the cutoff of 0.91. The answers are `classif`'s, and each judge was trained once, so small gaps mean little.

| Learned from | Same pairs found | Different pairs joined |
|---|---:|---:|
| 947 pairs, 28% of them same | 11 | 0 |
| the same 947, both answers with equal weight | 38 | 5 |
| 9,032 pairs from the commands above, 43% same | 77 | 5 |
| 9,328 pairs, 49% same (`same-v1`, the default) | 96 | 4 |

- Bring many examples from many programs. `semtrain` gives both answers equal weight, but it cannot make up for text that is missing.
- Train on lines as `semuniq` will read them. The third judge learned from lines with a date and a program in front, the test lines have none. With a date in front it finds 110 and joins 28, `same-v1` 103 and 17.
- Look for a word or a form that gives the answer away. In an early version the reworded lines had no date, and pairs with such a line said `same` four times as often as the others. A missing date hinted at the answer, and it has nothing to do with the problem. Now a reworded line gets the date and program of a real one. A customer name can do the same.

`pairs.tsv` holds your lines, and the model has learned from them. Git ignores `*.tsv` here. Share neither unless you would share the lines.

## Cards

`pii --card` prints what the model and the command around it can do together: versions, licenses, what the command adds, what was measured, what is weak and what nobody measured. `--card -j` prints the same as JSON, for a program that picks a tool. The figures belong to the named model versions. When Ollama has another version, the card says so, and a test fails when a tool's model changes and its card does not.

## For agents

`skills/semutils/SKILL.md` tells an agent which command answers which question, what comes back and what the exit codes mean. Claude Code and Codex read the same file:

```bash
mkdir -p ~/.claude/skills ~/.agents/skills
ln -s "$PWD/skills/semutils" ~/.claude/skills/    # Claude Code
ln -s "$PWD/skills/semutils" ~/.agents/skills/    # Codex
```

The commands run on your machine, but what an agent reads of their output goes to its model. End the pipe with `pii --mask` when that matters.

Do not expect better answers from a strong model. In twelve runs on a made-up log and made-up customer mail, Claude Opus 5.6 found every problem with the right count, with the skill and without it, and on the log it read about as much. With the skill it picked up these commands unasked. Without it, it wrote a script of its own each time.

## Contract

- Input is files or stdin, `-` is stdin. `tail -f log | pii` works.
- Results go to stdout, notes to stderr. Exit 2 means the answer is incomplete.
- A command picks, orders, marks or masks your text. It never adds words of its own.
- No command changes your files, except `semlabel`, which writes the answers into the file you name. `piitrain` writes its model to `~/.local/share/semutils`.
- Input goes to a socket only you can open, or to the Ollama that `OLLAMA_HOST` names.
- `semutilsd` starts on first use and exits after an idle minute. `SEMUTILS_IDLE` sets the seconds.

## Install

Needs Python 3.12, `uv`, Ollama and [classif](https://github.com/Piotr1215/classif). Then get the two models and link the commands:

```bash
ollama pull embeddinggemma
uvx --from huggingface_hub hf download fastino/gliner2-privacy-filter-PII-multi --revision bb79244e189b0b5ae62b0abe00922b5931800864
ln -s "$PWD"/pii* "$PWD"/sem* ~/.local/bin/
```

`sempairs` also needs `ollama pull gemma4:e4b`. `piitrain` runs best on an NVIDIA card with 3 GB free. `semtrain` needs an NVIDIA card with 4 GB free and `ollama pull qwen3:0.6b`. Its libraries and the model it starts from are fetched on the first run and take 8 GB of disk.

Tests need no model: `python3 -m unittest discover -s tests`

## License

MIT, see [LICENSE](LICENSE). The models have their own licenses, `--card` names them.
