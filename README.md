# aiutils

Small local models as Unix commands, in the spirit of coreutils and moreutils. Text in, text out, and an exit code.

| Command | What it does | Runner |
| --- | --- | --- |
| `pii` | Finds or masks personal data, with exact rules and a model side by side | `aiutilsd`, [GLiNER2-PII](https://huggingface.co/fastino/gliner2-privacy-filter-PII-multi) on the CPU |
| `ssort` | Sorts lines by closeness to a meaning | Ollama, `embeddinggemma` |

[classif](https://github.com/Piotr1215/classif) is the `test` of the family: one question, one text, one exit code.

```bash
git diff | pii                                    # line:col, kind, text, who caught it
pii --mask < mail.txt | ssort "wants an answer"   # commands chain
pii --diff notes/*.md                             # what only one side caught
pii -q draft.md && echo "do not post this"        # exit 0 found, 1 nothing, 2 error
```

## Rules and model

Neither side is enough. In `examples/mail.txt` the rules find 4 of 10 items, the ones with a fixed form. The model adds the names, the street, the local phone number and the birthday. The rules check the model in turn: a guess that cannot be an e-mail address is dropped, and a card number whose checksum fails is `disputed`.

`pii` misses things. Read the text yourself before you publish it.

## Contract

- Input is files or stdin, `-` is stdin. `tail -f log | pii` works.
- Results go to stdout, notes to stderr. Exit 2 means the answer is incomplete.
- A command picks, orders, marks or masks your text. It never adds words of its own.
- Input goes to a socket only you can open, or to the Ollama that `OLLAMA_HOST` names.
- `aiutilsd` starts on first use and exits after an idle minute. `AIUTILS_IDLE` sets the seconds.

## Install

Needs Python 3.12, `uv` and Ollama. Then get the two models and link the commands:

```bash
ollama pull embeddinggemma
uvx --from huggingface_hub hf download fastino/gliner2-privacy-filter-PII-multi --revision bb79244e189b0b5ae62b0abe00922b5931800864
ln -s "$PWD/pii" "$PWD/ssort" ~/.local/bin/
```

Tests need no model: `python3 -m unittest discover -s tests`
