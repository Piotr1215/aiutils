"""The runners behind the tools: Ollama for what it can run, semutilsd for what it
cannot, started when it is not running. The tools stay plain Python that starts
at once, and a runner can change without touching them."""
import json
import math
import os
import pathlib
import socket
import subprocess
import time
import urllib.error
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
WINDOW, OVERLAP = 800, 150   # characters; the model is fastest at this size and slows sharply past 2000
START = 90   # seconds semutilsd may take to load the model


def socket_path():
    if p := os.environ.get("SEMUTILS_SOCKET"):
        return pathlib.Path(p)
    return pathlib.Path(os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}") / "semutils" / "semutilsd.sock"


def connect():
    s = socket.socket(socket.AF_UNIX)
    s.settimeout(120)
    try:
        s.connect(str(socket_path()))
    except OSError:
        s.close()
        raise
    return s


def started():
    """A connection to semutilsd, started first if need be."""
    try:
        return connect()
    except (FileNotFoundError, ConnectionRefusedError):
        if os.environ.get("SEMUTILS_NO_START"):
            raise RuntimeError("semutilsd is not running") from None
    log = pathlib.Path(os.environ.get("XDG_CACHE_HOME") or pathlib.Path.home() / ".cache") / "semutils" / "semutilsd.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as out:
        child = subprocess.Popen([HERE / "semutilsd", str(socket_path())], stdin=subprocess.DEVNULL, stdout=out, stderr=out, start_new_session=True)
    end = time.monotonic() + START
    while time.monotonic() < end:
        time.sleep(0.1)
        try:
            return connect()
        except (FileNotFoundError, ConnectionRefusedError):
            if child.poll():   # 0 means another one is starting
                break
    raise RuntimeError(f"semutilsd did not start, see {log}")


def spans(text, labels, threshold):
    """[(start, end, label, score)] the model finds in text, in text order. A
    long text goes in windows that overlap, so a name on a border is whole in
    the first of the two and its rest is left out of the second."""
    out = []
    for at in range(0, max(len(text) - OVERLAP, 1), WINDOW):
        kept = max((e for _, e, *_ in out), default=0)
        for s, e, label, p in ask(text[at:at + WINDOW + OVERLAP], labels, threshold):
            if at + s >= kept and (s < WINDOW or at + WINDOW + OVERLAP >= len(text)):
                out.append((at + s, at + e, label, p))
    return out


def ask(text, labels, threshold):
    body = {"text": text.encode("utf-8", "replace").decode(), "labels": labels, "threshold": threshold}
    return [tuple(x) for x in semutilsd(body)["spans"]]


def names(guesses):
    """For each (guess marked in its context, score): whether the checker calls
    it a name. None when no checker is installed."""
    return semutilsd({"check": [(text.encode("utf-8", "replace").decode(), p) for text, p in guesses]})["names"]


def semutilsd(body):
    with started() as s, s.makefile("rw", encoding="utf-8") as f:
        f.write(json.dumps(body) + "\n")
        f.flush()
        answer = f.readline()
    if not answer:
        raise RuntimeError("semutilsd closed the connection without an answer")
    answer = json.loads(answer)
    if "error" in answer:
        raise RuntimeError(answer["error"])
    return answer


def ollama(path, body=None, timeout=120):
    """The parsed answer of one Ollama call: a POST of body, or a GET without one."""
    host = os.environ.get("OLLAMA_HOST") or "127.0.0.1:11434"
    url = host if "://" in host else f"http://{host}"
    data = None if body is None else json.dumps({**body, "keep_alive": "60s"}).encode()
    req = urllib.request.Request(f"{url}{path}", data, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"Ollama: {e.read().decode(errors='replace').strip()}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"Ollama does not answer at {url}: {e.reason}") from e
    except TimeoutError:
        raise RuntimeError(f"Ollama at {url} gave no answer in {timeout} seconds, it may be busy with another model") from None


def embeddings(texts, name):
    """One vector of length 1 per text, from Ollama."""
    return [v for i in range(0, len(texts), 128)
            for v in ollama("/api/embed", {"model": name, "input": texts[i:i + 128]})["embeddings"]]


def package(name):
    """What semtrain stored inside the judge: its question, its cutoff, how it did. {} for a model that carries nothing."""
    info = ollama("/api/show", {"model": name})["model_info"]
    return {k.removeprefix("semutils."): v for k, v in info.items() if k.startswith("semutils.")}


def prompt(question, text):
    """What the small judge reads, in training (semtrain) and in use."""
    return (f"<|im_start|>system\n{question}<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")


def yes(name, question, text):
    """p(yes) from a fine-tuned Qwen3 that answers question about text with one
    token. The prompt is the one it was trained on, so Ollama adds nothing. None
    when it wants to write something else, as a model without that training does."""
    got = ollama("/api/generate", {"model": name, "prompt": prompt(question, text), "raw": True, "stream": False, "logprobs": True,
                                   "top_logprobs": 20, "options": {"temperature": 0, "num_predict": 1}})
    p = {t["token"]: t["logprob"] for t in got["logprobs"][0]["top_logprobs"]}
    if "yes" not in p and "no" not in p:
        return None
    return 1 / (1 + math.exp(p.get("no", -50.0) - p.get("yes", -50.0)))
