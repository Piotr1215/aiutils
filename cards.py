"""TOOL --card: what the pair of model and command can do, as measured. The
figures hold for the model versions a card names, so it also says when Ollama
runs another one. cards/*.json is the source, and --card -j prints it."""
import json
import pathlib
import textwrap

import model

HERE = pathlib.Path(__file__).resolve().parent / "cards"
STATE = {"other": "ANOTHER VERSION is installed: the figures below are not about it", "missing": "not installed"}


def installed():
    """{name: digest} of Ollama's models, or None when it does not answer."""
    try:
        return {m["name"]: m["digest"] for m in model.ollama("/api/tags", timeout=5)["models"]}
    except (OSError, RuntimeError):
        return None


def load(tool):
    """The card, with "installed" for each Ollama model: same, other, missing or unknown."""
    card = json.loads((HERE / f"{tool}.json").read_text())
    have = installed() if any(m["runner"] == "ollama" for m in card["models"]) else None
    for m in card["models"]:
        if m["runner"] == "ollama":
            got = None if have is None else have.get(m["name"], "")
            m["installed"] = "unknown" if got is None else "missing" if not got else "same" if got == m["version"] else "other"
    return card


def text(card):
    def item(line):
        return textwrap.fill(line, 100, initial_indent="  ", subsequent_indent="    ", break_long_words=False, break_on_hyphens=False)

    out = [f"{card['tool']}: {card['does']}", "", item(f"in    {card['in']}"), item(f"out   {card['out']}"),
           item("exit  " + ", ".join(f"{code} {what}" for code, what in card["exit"].items()))]
    for m in card["models"]:
        out += ["", f"MODEL {m['name']} @ {m['version'][:12]}", item(m["role"]), item(f"{m['runner']}, {m['memory']}, {m['license']}")]
        if m.get("installed") in STATE:
            out.append(item(STATE[m["installed"]]))
    out += ["", "COMMAND adds", *map(item, card["harness"])]
    out += ["", "MEASURED", *(item(f"{m['what']}: {m['result']} ({m['on']})") for m in card["measured"])]
    out += ["", "WEAK", *map(item, card["weak"]), "", "NOT MEASURED", *map(item, card["unmeasured"])]
    return "\n".join(out)


def show(tool, as_json):
    card = load(tool)
    print(json.dumps(card, ensure_ascii=False) if as_json else text(card))
    return 0
