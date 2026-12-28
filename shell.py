"""What every tool here shares with grep and sort: files or stdin in, results
on stdout, notes on stderr, and an exit code a script can branch on."""
import argparse
import os
import signal
import sys
import traceback

FOUND, NONE, ERROR = 0, 1, 2


def note(tool, message):
    print(f"{tool}: {message}", file=sys.stderr)


def options():
    """The arguments before --, after which everything is text."""
    args = sys.argv[1:]
    return args[:args.index("--")] if "--" in args else args


def card(tool):
    """--card works alone, like --help, so it is read before the other arguments."""
    import cards
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("-j", "--json", action="store_true")
    ap.add_argument("-m", "--model")
    a, _ = ap.parse_known_args(options())
    return cards.show(tool, a.json, a.model)


def run(tool, main):
    """Exit with main's code. A closed pipe (| head) ends the tool quietly, as
    it ends grep; any other failure is one line on stderr and exit 2."""
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    try:
        code = card(tool) if "--card" in options() else main()
        sys.stdout.flush()
    except KeyboardInterrupt:
        code = 130
    except (OSError, RuntimeError) as e:
        note(tool, e)
        code = ERROR
    except Exception:  # noqa: BLE001 - Python would exit 1, which here means nothing found
        traceback.print_exc()
        code = ERROR
    sys.exit(code)


def blocks(fd, limit=800):
    """Text from fd in blocks of whole lines, each at most about limit
    characters, as soon as the lines arrive, so `tail -f | tool` works. Only a
    line longer than limit makes a longer block. Joined, the blocks are the
    input, byte for byte (surrogateescape keeps bytes that are not UTF-8)."""
    rest = b""
    while True:
        data = os.read(fd, 65536)
        rest += data
        cut = len(rest) if not data else rest.rfind(b"\n") + 1
        ready, rest = rest[:cut], rest[cut:]
        block = ""
        for line in ready.decode("utf-8", "surrogateescape").split("\n"):
            line += "\n"
            if block and len(block) + len(line) > limit:
                yield block
                block = ""
            block += line
        block = block[:-1]   # split() saw one line end more than there is
        if block:
            yield block
        if not data:
            return


def inputs(files):
    """(name, fd) for each FILE, or stdin for none and for -."""
    if not files and sys.stdin.isatty():
        raise RuntimeError("no input: name a FILE or pipe text in")
    for name in files or ["-"]:
        if name == "-":
            yield "-", sys.stdin.fileno()
        else:
            fd = os.open(name, os.O_RDONLY)
            try:
                yield name, fd
            finally:
                os.close(fd)
