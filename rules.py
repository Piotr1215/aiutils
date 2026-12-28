"""The exact half of pii. find() reports what a pattern plus a checksum or parser
confirms, and is blind to all it has no pattern for: names, street addresses, a
phone number written the local way. judge() holds the model's guesses to the
same facts."""
import ipaddress
import re

EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}")
IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?\b")
CARD = re.compile(r"(?<![\w.-])\d(?:[ -]?\d){12,18}(?![\w-]|\.\d)")
IP = re.compile(r"(?<![\w.])\d{1,3}(?:\.\d{1,3}){3}(?![\w]|\.\d)")
PHONE = re.compile(r"(?<![\w+])\+[1-9]\d{0,2}(?:[ ./-]?\(?\d{1,5}\)?){2,6}(?!\w)")


def iban_ok(text):
    s = text.replace(" ", "")
    return 15 <= len(s) <= 34 and int("".join(str(int(c, 36)) for c in s[4:] + s[:4])) % 97 == 1


def card_ok(text):
    digits = [int(c) for c in text if c.isdigit()][::-1]
    doubled = (sum(divmod(2 * d, 10)) for d in digits[1::2])
    return len(set(digits)) > 1 and (sum(digits[::2]) + sum(doubled)) % 10 == 0


def ip_ok(text):
    try:
        ipaddress.ip_address(text)
    except ValueError:
        return False
    return True


def phone_ok(text):
    return 8 <= sum(c.isdigit() for c in text) <= 15


RULES = {"email": (EMAIL, None), "iban": (IBAN, iban_ok), "card": (CARD, card_ok),
         "ip": (IP, ip_ok), "phone": (PHONE, phone_ok)}


def find(text, kinds):
    """[(start, end, kind)] for every confirmed match, in text order."""
    out = []
    for kind, (pattern, ok) in RULES.items():
        if kind in kinds:
            out += [(m.start(), m.end(), kind) for m in pattern.finditer(text) if not ok or ok(m.group())]
    return sorted(out)


def digits(text):
    return sum(c.isdigit() for c in text)


# What a guess of this kind has at the very least. An address spelled out,
# "anna at example dot com", stays possible.
SHAPE = {"email": lambda t: re.search(r"@|\W(?:at|ät)\W", t), "iban": lambda t: re.match(r"[A-Za-z]{2}\d\d", t) and 15 <= len(t.replace(" ", "")) <= 34,
         "card": lambda t: digits(t) >= 12, "phone": lambda t: digits(t) >= 5,
         "ip": lambda t: any(map(ip_ok, re.findall(r"[0-9a-fA-F:]*:[0-9a-fA-F:]+|[\d.]+", t))),
         "birthday": lambda t: digits(t) and not re.fullmatch(r"\d{4}", t)}
CHECKED = {"iban": iban_ok, "card": card_ok}


def judge(text, kind):
    """What the rules say to a guess the model made alone: None for impossible,
    "disputed" when its checksum fails, else "model"."""
    if kind in SHAPE and not SHAPE[kind](text):
        return None
    return "disputed" if kind in CHECKED and not CHECKED[kind](text) else "model"
