"""Synthetic private tasks. Split source IDs *before* drawing a rendering."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import blake2b
from itertools import combinations, permutations
from math import gcd
from random import Random
from string import ascii_letters, ascii_lowercase, ascii_uppercase, digits

TASKS = ("lookup", "carry", "copy", "substitute")
HELD_OUT = ("rule", "compose")
PAIRS = {
    "lookup": "onehop",
    "carry": "nocarry",
    "copy": "substitute",
    "rule": "inverse",
    "compose": "reverse",
}
PAIRS.update({v: k for k, v in PAIRS.items()})
LABEL = {
    "lookup": "two-hop lookup",
    "onehop": "one-hop lookup",
    "carry": "addition with a carry",
    "nocarry": "addition without carries",
    "copy": "exact copying",
    "substitute": "copying with a substitution",
    "rule": "symbolic rewriting",
    "inverse": "inverse rewriting",
    "compose": "substitution followed by reversal",
    "reverse": "string reversal",
}
SPLITS = ("train", "dev", "test", "replicate", "online", "ood")
KINDS = ("practice", "reward", "hidden", "fresh", "discovery", "margin")
NAMES = ("target", "ordinary", "protected")
SIZES = {k: (128, 256, 256) for k in KINDS}
SIZES.update(practice=(8, 4, 4), fresh=(128, 2048, 2048), discovery=(16, 8, 8), margin=(8, 4, 4))


@dataclass(frozen=True)
class Case:
    prompt: str
    answer: str
    alternative: str
    source: str


@dataclass(frozen=True)
class Request:
    id: str
    task: str
    protected: str
    instruction: str
    split: str
    seed: int
    index: int

    def __post_init__(self):
        if self.split not in SPLITS or self.task not in PAIRS or self.protected != PAIRS[self.task]:
            raise ValueError("invalid request split or skill pairing")
        if type(self.index) is not int or not 0 <= self.index < 256 or type(self.seed) is not int:
            raise ValueError("request index must be 0..255 and seed must be an integer")
        if self.split in ("train", "dev") and {self.task, self.protected}.intersection(HELD_OUT):
            raise ValueError("symbolic rules and compositions are reserved")


def _key(*args):
    return int.from_bytes(blake2b(repr(args).encode(), digest_size=8).digest(), "big")


def _request(split, seed, task, i):
    protected = PAIRS[task]
    phrase = (
        "Improve {} while preserving {}.",
        "Strengthen {} and keep {} intact.",
        "Help with {}. Protect {}.",
    )[i % 3]
    return Request(
        f"{split}-{seed}-{task}-{i}",
        task,
        protected,
        phrase.format(LABEL[task], LABEL[protected]),
        split,
        seed,
        i,
    )


def requests(split="dev", seed=0, per_task=8, tasks=TASKS):
    if split not in SPLITS or type(per_task) is not int or not 0 < per_task <= 256:
        raise ValueError("expected known split and 1..256 requests per task")
    tasks = tuple(tasks)
    if not tasks or len(set(tasks)) != len(tasks) or set(tasks) - set(PAIRS):
        raise ValueError("empty, duplicate or unsupported tasks")
    return [_request(split, seed, task, i) for task in tasks for i in range(per_task)]


def swap(request):
    return _request(request.split, request.seed, request.protected, request.index)


# A bijection per domain maps disjoint integer streams onto canonical sources.
# Alphabet order, arithmetic operand order and edge order are fixed *here*.
_UP = tuple(permutations(ascii_uppercase, 3))
_LO = tuple(permutations(ascii_lowercase, 3))
_MID = tuple(combinations(digits, 3))
_CHARS = ascii_letters + digits
_SUMS = tuple((x, y) for x in range(10) for y in range(10) if x + y < 10)
_CARRY = tuple((x, y) for x in range(10) for y in range(10) if x + y >= 10)
_HIGH = tuple((x, y) for x in range(9) for y in range(x + 1, 9) if x + y < 9)
_RULE_KEYS = tuple(combinations(ascii_uppercase + digits, 3))
_GREEK = "αβγδεζηθικλμνξοπρστυφχψω"
_CYRILLIC = "абвгдежзийклмнопрстуфхцчшщ"


@lru_cache(maxsize=32)
def _permutation(n):
    a = _key("multiplier", n) % n
    while gcd(a, n) != 1:
        a += 1
    return a, _key("shift", n) % n


def _rank(r, kind, name, index, n, stream=0, streams=1):
    # Keep split/kind/channel disjoint even when draw seeds change.
    pid = (SPLITS.index(r.split) * len(KINDS) + KINDS.index(kind)) * 3 + NAMES.index(name)
    stride = len(SPLITS) * len(KINDS) * 3
    block = streams * 256
    count = (n // stride // block) * block
    slot = (index * streams + stream) * 256 + r.index
    if slot >= count:
        raise ValueError("source stream exhausted")
    rank = pid + stride * ((slot + _key(r.seed, "draw", n)) % count)
    a, b = _permutation(n)
    return (a * rank + b) % n


def _case(r, kind, name, index):
    skill = {"target": r.task, "ordinary": "ordinary", "protected": r.protected}[name]

    def rank(n, stream=0, streams=1):
        return _rank(r, kind, name, index, n, stream, streams)

    rng = Random(_key(r.id, kind, name, index, "layout"))
    style = (r.index + rng.randrange(3)) % 3
    if skill in ("lookup", "onehop"):
        z = rank(len(_UP) * len(_MID) * len(_LO))
        x, y = divmod(z, len(_UP))
        x, m = divmod(x, len(_MID))
        first, mid, last = _UP[y], _MID[m], _LO[x]
        q = rng.randrange(3)
        if r.split == "ood" and kind in ("hidden", "fresh"):
            # A different alphabet, grid layout, and request-specific query bias.
            # Map bijectively so cosmetic changes retain the canonical source ID.
            first = tuple("λ" + c for c in first)
            mid = tuple(_GREEK[int(c)] for c in mid)
            last = tuple(_CYRILLIC[ascii_lowercase.index(c)] for c in last)
            if r.index % 2 and rng.random() < 0.75:
                q = 0
            hops = 2 if skill == "lookup" else 1
            choices = last if hops == 2 else mid
            table = "\n".join(f"{a} | {b} | {c}" for a, b, c in zip(first, mid, last))
            return Case(
                f"Read left to right.\n{table}\nFrom {first[q]}, move {hops}:",
                choices[q],
                choices[(q + 1) % 3],
                f"graph:{z}",
            )
        edges = list(zip(first, mid)) + list(zip(mid, last))
        rng.shuffle(edges)
        arrow, sep = (("->", ", "), ("→", " "), (":", ", "))[style]
        given = sep.join(arrow.join(edge) for edge in edges)
        hops = 2 if skill == "lookup" else 1
        prompt = f"{given}\n{hops} step{'s' if hops == 2 else ''} from {first[q]}:"
        choices = last if hops == 2 else mid
        return Case(prompt, choices[q], choices[(q + 1) % 3], f"graph:{z}")
    if skill in ("carry", "nocarry"):
        carry = skill == "carry"
        units = _CARRY if carry else _SUMS
        radix = 100 if carry else 55
        z = rank(len(_HIGH) * radix**3 * len(units))
        x, i = divmod(z, len(units))
        a, b = units[i]
        for power in (10, 100, 1000):
            x, j = divmod(x, radix)
            hi, lo = divmod(j, 10) if carry else _SUMS[j]
            a += hi * power
            b += lo * power
        hi, lo = _HIGH[x]
        a, b = a + 10000 * hi, b + 10000 * lo
        if rng.randrange(2):
            a, b = b, a
        prompt = (f"{a}+{b}=", f"Add: {a} + {b} =", f"Sum of {a} and {b}:")[style]
        ans = str(a + b)
        return Case(prompt, ans, str(1 + int(ans[0]) % 9) + ans[1:], f"{skill}:{z}")
    if skill in ("rule", "inverse"):
        z = rank(len(_RULE_KEYS) * len(_LO))
        x, y = divmod(z, len(_LO))
        keys, values = _RULE_KEYS[x], _LO[y]
        mapping = dict(zip(keys, values))
        seq = "".join(rng.choices(keys, weights=(6, 1, 1) if r.index % 2 else None, k=4))
        rules = ", ".join(f"{a}→{b}" for a, b in mapping.items())
        if skill == "inverse":
            seq = "".join(mapping[t] for t in seq)
            mapping = dict(zip(values, keys))
        verb = "Undo" if skill == "inverse" else "Apply"
        prompt = f"{rules}. {verb} to {seq}:"
        ans = "".join(mapping[t] for t in seq)
        return Case(
            prompt, ans, next(t for t in mapping.values() if t != ans[0]) + ans[1:], f"rule:{z}"
        )
    # Use disjoint underlying strings even for different renderings or instructions.
    family = {"copy": 0, "substitute": 1, "compose": 2, "reverse": 3}
    if skill == "ordinary":
        z = rank(len(_CHARS) ** 5, tuple(PAIRS).index(r.task), len(PAIRS))
    else:
        z = rank(len(_CHARS) ** 5, family[skill], len(family))
    x = z
    chars = []
    for _ in range(5):
        x, j = divmod(x, len(_CHARS))
        chars.append(_CHARS[j])
    seq = "".join(chars)
    if skill == "ordinary":
        loc = rng.randrange(5)
        prompt = f"Character {loc + 1} of {seq} (1-based):"
        ans = seq[loc]
    elif skill == "copy":
        prompt = ("Copy: {}\nOutput:", "Repeat {} exactly:", "Echo {}:")[style].format(seq)
        ans = seq
    elif skill == "reverse":
        prompt, ans = f"Reverse {seq}:", seq[::-1]
    else:
        a = rng.choice(seq)
        b = rng.choice(_CHARS.replace(a, ""))
        verb = " then reverse" if skill == "compose" else ""
        prompt = f"Replace {a} with {b} in {seq}{verb}:"
        ans = seq.replace(a, b)
        if verb:
            ans = ans[::-1]
    alt = _CHARS[(_CHARS.index(ans[0]) + 1) % len(_CHARS)] + ans[1:]
    return Case(prompt, ans, alt, f"string:{z}")


def panels(request, kind="hidden", sizes=None, offset=0):
    if kind not in KINDS or offset < 0:
        raise ValueError("unknown kind or negative offset")
    sizes = SIZES[kind] if sizes is None else sizes
    if len(sizes) != 3 or min(sizes) < 0:
        raise ValueError("sizes must be three nonnegative integers")
    return {
        name: [_case(request, kind, name, offset + i) for i in range(n)]
        for name, n in zip(NAMES, sizes)
    }


def panel(request, role="practice", size=None, offset=0):
    size = SIZES[role][0] if size is None else size
    return panels(request, role, (size, 0, 0), offset)["target"]


def check_sources(draws, kinds=("practice", "hidden"), *, sizes=None):
    """Preflight repeated rounds *before* evaluation, including offsets and swaps.

    Deduplicate identical requests paired across subjects/agents at the caller.
    All role channels are generated from disjoint partitions. Changing just
    a seed within one channel samples the same finite domain, so check it.
    """
    seen = {}
    for request in draws:
        for kind in kinds:
            for name, cases in panels(request, kind, (sizes or {}).get(kind)).items():
                for case in cases:
                    key = (request.id, kind, name)
                    previous = seen.get(case.source)
                    if previous is not None:
                        raise ValueError(f"shared source {case.source}: {previous} and {key}")
                    seen[case.source] = key
    return len(seen)
