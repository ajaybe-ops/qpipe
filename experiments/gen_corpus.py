"""Generate reproducible synthetic corpora with ground truth.

Two corpora:
  web/       ~50 MB of crawl-like docs with planted exact dups, near dups,
             nav/license boilerplate and high-similarity template families that
             must NOT be merged (over-dedup ground truth).
  reasoning/ ~14k math/code reasoning traces with known correctness, planted
             duplicates of low-quality traces, k-sample self-consistency,
             human labels for judge calibration and a format-shifted eval set.

Synthetic text is used so that ground truth is exact; the pipeline itself has no
knowledge of the labels and does not consume them at run time.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from fractions import Fraction
from pathlib import Path

from qpipe.util import write_json, write_jsonl

SYL = ["ka", "lo", "mi", "ra", "ten", "dor", "sil", "var", "en", "quist", "bel", "nor", "tha", "zen", "pol", "ris"]
ADJ = ["rapid", "distributed", "silent", "economic", "regional", "complex", "modular", "ancient", "robust", "fragmented"]
NOUN = ["market", "protocol", "archive", "engine", "network", "policy", "harvest", "signal", "cluster", "ledger", "theory", "basin"]
VERB = ["expanded", "collapsed", "regulated", "measured", "redesigned", "questioned", "stabilised", "interleaved"]
PLACE = ["northern valley", "coastal district", "industrial belt", "capital region", "remote province", "river delta"]
TOPICS = {
    "tech": ["compiler", "runtime", "latency", "shard", "replica", "throughput", "kernel", "scheduler"],
    "bio": ["enzyme", "protein", "cell", "genome", "species", "habitat", "coral", "nutrient"],
    "law": ["statute", "liability", "contract", "tribunal", "precedent", "jurisdiction", "clause"],
    "geo": ["elevation", "sediment", "glacier", "fault", "erosion", "plateau", "watershed"],
}

SENT = [
    "The {adj} {noun} {verb} the {noun2} near the {place}.",
    "Researchers reported that the {noun} {verb} after the {noun2} was {adj}.",
    "In {year}, the {noun} of the {place} became a {adj} example of {noun2}.",
    "A {adj} {noun} can {verb} the {noun2} without changing the {place}.",
    "The {noun2} was {adj}, and the {noun} {verb} across the {place}.",
    "Most accounts of the {noun} describe a {adj} shift in the {noun2}.",
]

HEADER = (
    "Home | Products | Solutions | Pricing | Docs | Blog | Contact\n"
    "We use cookies to improve your experience. By continuing you agree to our Cookie Policy."
)
FOOTER = (
    "© 2024 Example Corp. All rights reserved.\n"
    "Privacy Policy | Terms of Service | Accessibility | Sitemap"
)
LICENSE = (
    "LICENSE NOTICE: This document is provided under the Example Open Content License v2.1.\n"
    "Redistribution requires attribution and preservation of this notice."
)


def make_vocab(rng: random.Random, n: int = 2200) -> list[str]:
    words = set()
    while len(words) < n:
        w = rng.choice(SYL) + rng.choice(SYL) + (rng.choice(SYL) if rng.random() < 0.5 else "")
        words.add(w)
    return sorted(words)


def gen_web_doc(rng: random.Random, vocab: list[str], topic: str, i: int) -> str:
    if rng.random() < 0.04:  # code-ish doc, deliberately structurally varied
        fn = f"fn_{i}_{rng.randint(1000, 9999)}"
        args = [f"a{rng.randint(1, 99)}" for _ in range(rng.randint(1, 3))]
        body = [f"def {fn}({', '.join(args)}):", f"    total = {rng.randint(0, 50)}"]
        for _ in range(rng.randint(4, 8)):
            var = f"v{rng.randint(1, 999)}"
            op = rng.choice(["+", "-", "*", "//"])
            body.append(f"    {var} = {rng.choice(args)} {op} {rng.randint(1, 37)}")
            if rng.random() < 0.4:
                body.append(f"    total = total {rng.choice(['+', '-'])} {var}")
        body.append(f"    return total % {rng.randint(2, 97)}")
        return "\n".join(body) + f"\n\n# example_{i}\nprint({fn}({', '.join(str(rng.randint(1, 20)) for _ in args)}))\n"
    n_par = rng.randint(3, 7)
    title = " ".join(rng.choice(vocab) for _ in range(rng.randint(4, 8))).title()
    tw = TOPICS[topic]
    paras = []
    for _ in range(n_par):
        lines = []
        for _ in range(rng.randint(2, 4)):
            s = rng.choice(SENT).format(
                adj=rng.choice(ADJ),
                noun=rng.choice(tw) if rng.random() < 0.6 else rng.choice(vocab),
                noun2=rng.choice(tw),
                verb=rng.choice(VERB),
                place=rng.choice(PLACE),
                year=rng.randint(1950, 2023),
            )
            lines.append(s)
        paras.append(" ".join(lines))
    return title + "\n\n" + "\n\n".join(paras)


def mutate_words(text: str, frac: float, rng: random.Random, vocab: list[str]) -> str:
    toks = text.split()
    n = max(1, int(len(toks) * frac))
    for idx in rng.sample(range(len(toks)), n):
        toks[idx] = rng.choice(vocab)
    return " ".join(toks)


def gen_web(out: Path, n_base: int = 25000, seed: int = 11) -> dict:
    rng = random.Random(seed)
    vocab = make_vocab(rng)
    domains = [f"site{i % 47}.example.com" for i in range(47)]
    docs: list[dict] = []
    did = 0

    def add(text, family, kind, domain, extra=None):
        nonlocal did
        rec = {
            "doc_id": did,
            "text": text,
            "family": family,
            "kind": kind,
            "domain": domain,
            "shard": f"web-{did // 5000:05d}",
        }
        if extra:
            rec.update(extra)
        docs.append(rec)
        did += 1

    for base in range(n_base):
        topic = rng.choice(list(TOPICS))
        text = gen_web_doc(rng, vocab, topic, base)
        domain = domains[0] if rng.random() < 0.18 else rng.choice(domains)
        decorated = text
        if rng.random() < 0.45:
            decorated = HEADER + "\n" + decorated
        if rng.random() < 0.10:
            decorated = decorated + "\n" + LICENSE
        if rng.random() < 0.45:
            decorated = decorated + "\n" + FOOTER
        add(decorated, base, "unique", domain)

        r = rng.random()
        if r < 0.16:
            for _ in range(rng.randint(1, 2)):
                add(decorated, base, "exact", domain, {"duplicate_of": did - 1})
        elif r < 0.48:
            frac = rng.choice([0.01, 0.02, 0.03, 0.05])
            near = mutate_words(decorated, frac, rng, vocab)
            add(near, base, "near", domain, {"edit_frac": frac})

        # hard negative: same page with different numeric facts. Must NOT merge.
        if rng.random() < 0.08 and re.search(r"\d", decorated):
            hard = re.sub(r"\d+", lambda m: str(int(m.group()) + 7), decorated)
            if hard != decorated:
                add(hard, 10_000_000 + base, "hard_neg", domain, {"twin_of": base})

    # template families: near-identical records that are semantically distinct
    items = ["widget", "gasket", "sensor", "cable", "bracket", "module", "valve", "relay"]
    for g in range(160):
        template_group = 1_000_000 + g
        for s in range(7):
            qty = rng.randint(1, 40)
            price = rng.randint(3, 400)
            total = qty * price
            text = (
                f"Invoice #{g:05d}-{s}\n"
                f"Customer: Account {rng.randint(10000, 99999)}\n"
                f"Date: 2024-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}\n"
                f"Item: {rng.choice(items)} Qty: {qty} Unit price: {price}\n"
                f"Subtotal: {total} Tax: {total // 10} Total: {total + total // 10}\n"
                f"Payment due within 30 days. Thank you for your business."
            )
            add(text, template_group, "template", "billing.example.com", {"template_group": template_group})

    out.parent.mkdir(parents=True, exist_ok=True)
    n = write_jsonl(out, docs)
    total = sum(len(d["text"].encode()) for d in docs)
    stats = {
        "docs": n,
        "bytes": total,
        "families": n_base,
        "exact_dups": sum(d["kind"] == "exact" for d in docs),
        "near_dups": sum(d["kind"] == "near" for d in docs),
        "hard_negatives": sum(d["kind"] == "hard_neg" for d in docs),
        "templates": sum(d["kind"] == "template" for d in docs),
        "template_groups": 160,
    }
    write_json(out.with_suffix(".stats.json"), stats)
    return stats


# ------------------------------------------------------------------ reasoning

MATH_TEMPLATES = ["apples", "speed", "area", "muladd", "fraction", "percent", "ratio"]


def gen_math(rng: random.Random, tid: int) -> dict:
    t = rng.choice(MATH_TEMPLATES)
    if t == "apples":
        a = rng.randint(30, 500)
        b = rng.randint(5, a - 5)
        ans = f"{a - b}"
        problem = f"A store has {a} apples and sells {b}. How many apples remain?"
        cot = (
            f"Step 1: Start with {a} apples.\n"
            f"Step 2: Subtract the {b} apples sold.\n"
            f"Step 3: {a} - {b} = {a - b}.\n"
            f"Answer: {a - b}"
        )
        wrong = str(a - b + rng.choice([-9, -3, 2, 7]))
    elif t == "speed":
        h = rng.randint(2, 9)
        v = rng.randint(10, 95)
        d = h * v
        ans = f"{v}"
        problem = f"A train travels {d} km in {h} hours. What is its average speed in km/h?"
        cot = (
            f"Step 1: Distance is {d} km, time is {h} hours.\n"
            f"Step 2: Speed = distance / time = {d} / {h}.\n"
            f"Step 3: {d} / {h} = {v}.\n"
            f"Answer: {v}"
        )
        wrong = str(v + rng.choice([-7, 3, 11]))
    elif t == "area":
        a = rng.randint(4, 60)
        b = rng.randint(4, 60)
        ans = f"{a * b}"
        problem = f"A rectangle has length {a} and width {b}. What is its area?"
        cot = (
            f"Step 1: Area of a rectangle is length times width.\n"
            f"Step 2: Multiply {a} by {b}.\n"
            f"Step 3: {a} * {b} = {a * b}.\n"
            f"Answer: {a * b}"
        )
        wrong = str(a * b + rng.choice([-5, 4, 12]))
    elif t == "muladd":
        a, b, c = rng.randint(3, 30), rng.randint(3, 30), rng.randint(1, 50)
        ans = f"{a * b + c}"
        problem = f"Compute {a} * {b} + {c}."
        cot = (
            f"Step 1: Multiply {a} and {b} to get {a * b}.\n"
            f"Step 2: Add {c} to {a * b}.\n"
            f"Step 3: {a * b} + {c} = {a * b + c}.\n"
            f"Answer: {a * b + c}"
        )
        wrong = str(a * b + c + rng.choice([-4, 6]))
    elif t == "fraction":
        b = rng.choice([4, 5, 6, 8, 9, 10, 12])
        a1 = rng.randint(1, b - 1)
        a2 = rng.randint(1, b - 1)
        f = Fraction(a1 + a2, b)
        ans = f"{f.numerator}/{f.denominator}"
        problem = f"Compute {a1}/{b} + {a2}/{b}. Give the answer as a simplified fraction."
        cot = (
            f"Step 1: The denominators are equal, so add the numerators: {a1} + {a2} = {a1 + a2}.\n"
            f"Step 2: The sum is {a1 + a2}/{b}.\n"
            f"Step 3: Simplify {a1 + a2}/{b} = {ans}.\n"
            f"Answer: {ans}"
        )
        wrong = f"{a1 + a2 - 1}/{b}"
    elif t == "percent":
        p = rng.choice([5, 10, 12, 15, 20, 25, 40])
        n = rng.choice([40, 80, 120, 200, 240, 360])
        ans = f"{n * p // 100}"
        problem = f"What is {p}% of {n}?"
        cot = (
            f"Step 1: Convert {p}% to {p}/100.\n"
            f"Step 2: Multiply {n} by {p}/100.\n"
            f"Step 3: {n} * {p} / 100 = {ans}.\n"
            f"Answer: {ans}"
        )
        wrong = str(int(ans) + rng.choice([-6, 5]))
    else:
        k = rng.randint(2, 9)
        x = rng.randint(2, 40) * k
        n = rng.choice([3, 4, 5, 6, 7])
        unit = x // k
        ans = f"{unit * n}"
        problem = f"If {k} items cost ${x}, how much do {n} identical items cost?"
        cot = (
            f"Step 1: Unit price = {x} / {k} = {unit}.\n"
            f"Step 2: Multiply the unit price by {n}.\n"
            f"Step 3: {unit} * {n} = {unit * n}.\n"
            f"Answer: {unit * n}"
        )
        wrong = str(unit * n + rng.choice([-4, 8]))

    correct = rng.random() > 0.28
    answer = ans if correct else wrong
    if not correct:
        cot = cot.replace(f"Answer: {ans}", f"Answer: {answer}")
        cot = cot.replace(f"= {ans}.", f"= {answer}.")
    fmt = rng.choice(["plain", "boxed"])
    if fmt == "boxed":
        cot = cot.replace(f"Answer: {answer}", f"\\boxed{{{answer}}}")
    return {
        "trace_id": f"m{tid}",
        "problem_id": f"m{tid}",
        "kind": "math",
        "problem": problem,
        "cot": cot,
        "answer": answer,
        "expected": ans,
        "correct": correct,
        "answer_format": fmt,
    }


CODE_TASKS = [
    ("add", "def solve(a, b):\n    return a + b\n", ["assert solve(2, 3) == 5", "assert solve(-1, 1) == 0"]),
    ("is_even", "def solve(n):\n    return n % 2 == 0\n", ["assert solve(4) is True", "assert solve(7) is False"]),
    (
        "factorial",
        "def solve(n):\n    out = 1\n    for i in range(2, n + 1):\n        out *= i\n    return out\n",
        ["assert solve(0) == 1", "assert solve(5) == 120"],
    ),
    (
        "count_vowels",
        "def solve(s):\n    return sum(c in 'aeiou' for c in s.lower())\n",
        ["assert solve('hello') == 2", "assert solve('xyz') == 0"],
    ),
    ("rev", "def solve(s):\n    return s[::-1]\n", ["assert solve('abc') == 'cba'"]),
    ("max3", "def solve(a, b, c):\n    return max(a, b, c)\n", ["assert solve(1, 9, 3) == 9"]),
    (
        "fib",
        "def solve(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
        ["assert solve(0) == 0", "assert solve(10) == 55"],
    ),
]


def gen_code(rng: random.Random, tid: int) -> dict:
    name, code, tests = CODE_TASKS[tid % len(CODE_TASKS)]
    correct = rng.random() > 0.30
    if not correct:
        lines = code.split("\n")
        for i, ln in enumerate(lines):
            if "return" in ln:
                if "+" in ln:
                    lines[i] = ln.replace("+", "-")
                elif "%" in ln:
                    lines[i] = ln.replace("%", "+")
                elif "*" in ln:
                    lines[i] = ln.replace("*", "+")
                else:
                    lines[i] = ln.replace("return", "return not")
                break
        code = "\n".join(lines)
    problem = f"Write a Python function `solve` that implements {name}."
    cot = (
        f"Plan: implement {name} directly.\n"
        f"Edge cases: empty input and small values.\n"
        f"Implementation:\n```python\n{code}```\n"
        f"Tests: {'; '.join(tests)}"
    )
    return {
        "trace_id": f"c{tid}",
        "problem_id": f"c{tid}",
        "kind": "code",
        "problem": problem,
        "cot": cot,
        "code": code,
        "tests": tests,
        "answer": "implementation complete",
        "expected": "tests pass",
        "correct": correct,
        "answer_format": "code",
    }


HELDOUT_CODE_TASKS = [
    ("is_palindrome", "def solve(s):\n    return s == s[::-1]\n", ["assert solve('racecar') is True", "assert solve('abc') is False"]),
    ("sum_squares", "def solve(n):\n    return sum(i * i for i in range(1, n + 1))\n", ["assert solve(0) == 0", "assert solve(4) == 30"]),
    ("count_words", "def solve(s):\n    return len(s.split())\n", ["assert solve('a b c') == 3", "assert solve('') == 0"]),
    ("clamp", "def solve(x, lo, hi):\n    return max(lo, min(x, hi))\n", ["assert solve(5, 0, 3) == 3", "assert solve(-1, 0, 3) == 0"]),
    ("gcd", "def solve(a, b):\n    while b:\n        a, b = b, a % b\n    return a\n", ["assert solve(12, 18) == 6", "assert solve(7, 13) == 1"]),
    ("abs_diff", "def solve(a, b):\n    return abs(a - b)\n", ["assert solve(2, 9) == 7", "assert solve(4, 4) == 0"]),
    ("repeat", "def solve(s, n):\n    return s * n\n", ["assert solve('ab', 3) == 'ababab'", "assert solve('x', 0) == ''"]),
    ("first_unique", "def solve(s):\n    for c in s:\n        if s.count(c) == 1:\n            return c\n    return ''\n", ["assert solve('aabbc') == 'c'", "assert solve('aabb') == ''"]),
]


def gen_math_heldout(rng: random.Random, tid: int) -> dict:
    """Held-out math with *different surface templates* from training.

    Reusing the training templates would make the contamination audit meaningless:
    changing only the operands leaves most 13-grams intact. These templates share
    the skills, not the wording.
    """
    t = rng.choice(["depot", "cyclist", "garden", "expr", "percent", "pens"])
    if t == "depot":
        a = rng.randint(60, 900)
        b = rng.randint(5, a - 5)
        ans = f"{a - b}"
        problem = f"A depot received {a} boxes and dispatched {b} of them. How many boxes are left?"
        cot = (
            f"First, the depot started with {a} boxes.\n"
            f"Next, subtract the {b} boxes dispatched.\n"
            f"Therefore {a} - {b} = {ans}.\n"
            f"The result is {ans}."
        )
    elif t == "cyclist":
        h = rng.randint(2, 11)
        v = rng.randint(8, 70)
        d = h * v
        ans = f"{v}"
        problem = f"A cyclist covers {d} km in {h} hours. Find the average speed in km/h."
        cot = (
            f"First, average speed is distance divided by time.\n"
            f"Next, divide {d} by {h}.\n"
            f"Therefore {d} / {h} = {v}.\n"
            f"The result is {v}."
        )
    elif t == "garden":
        a = rng.randint(6, 80)
        b = rng.randint(6, 80)
        ans = f"{a * b}"
        problem = f"A rectangular garden measures {a} m by {b} m. Determine its area in square metres."
        cot = (
            f"First, the area of a rectangle is length times width.\n"
            f"Next, multiply {a} by {b}.\n"
            f"Therefore {a} * {b} = {a * b}.\n"
            f"The result is {a * b}."
        )
    elif t == "expr":
        a, b, c = rng.randint(4, 40), rng.randint(4, 40), rng.randint(2, 70)
        ans = f"{a * b - c}"
        problem = f"Evaluate the expression {a} * {b} - {c}."
        cot = (
            f"First, multiply {a} by {b} to obtain {a * b}.\n"
            f"Next, subtract {c}.\n"
            f"Therefore {a * b} - {c} = {ans}.\n"
            f"The result is {ans}."
        )
    elif t == "percent":
        p = rng.choice([6, 8, 14, 18, 22, 30, 35, 45])
        n = rng.choice([60, 90, 140, 220, 280, 400])
        ans = f"{n * p // 100}"
        problem = f"Find {p} percent of {n}."
        cot = (
            f"First, write {p} percent as {p}/100.\n"
            f"Next, multiply {n} by {p}/100.\n"
            f"Therefore the value is {ans}.\n"
            f"The result is {ans}."
        )
    else:
        k = rng.randint(2, 11)
        x = rng.randint(2, 50) * k
        n = rng.choice([3, 4, 5, 6, 8])
        unit = x // k
        ans = f"{unit * n}"
        problem = f"If {k} pens cost ${x}, what is the cost of {n} pens?"
        cot = (
            f"First, find the unit price: {x} / {k} = {unit}.\n"
            f"Next, multiply by {n}.\n"
            f"Therefore {unit} * {n} = {ans}.\n"
            f"The result is {ans}."
        )
    fmt = rng.choice(["plain", "boxed"])
    if fmt == "boxed":
        cot = cot.replace(f"The result is {ans}.", f"\\boxed{{{ans}}}")
    return {
        "trace_id": f"h{tid}",
        "problem_id": f"h{tid}",
        "kind": "math",
        "problem": problem,
        "cot": cot,
        "answer": ans,
        "expected": ans,
        "correct": True,
        "answer_format": fmt,
        "quality": 0.92,
    }


def gen_code_heldout(rng: random.Random, tid: int) -> dict:
    name, code, tests = HELDOUT_CODE_TASKS[tid % len(HELDOUT_CODE_TASKS)]
    problem = f"Implement a Python function `solve` for the {name} task."
    cot = (
        f"Approach: solve {name} directly.\n"
        f"Checks: empty and small inputs.\n"
        f"Code:\n```python\n{code}```\n"
        f"Validation: {'; '.join(tests)}"
    )
    return {
        "trace_id": f"h{tid}",
        "problem_id": f"h{tid}",
        "kind": "code",
        "problem": problem,
        "cot": cot,
        "code": code,
        "tests": tests,
        "answer": "implementation complete",
        "expected": "tests pass",
        "correct": True,
        "answer_format": "code",
        "quality": 0.92,
    }


def gen_reasoning(out: Path, n: int = 12000, seed: int = 23) -> dict:
    rng = random.Random(seed)
    docs: list[dict] = []
    for i in range(n):
        tr = gen_code(rng, i) if rng.random() < 0.30 else gen_math(rng, i)
        tr["teacher"] = rng.choice(["teacher-v1", "teacher-v2", "teacher-v3"])
        # Self-consistency samples are deliberately imperfect: a correct trace can
        # still have a split vote, and a wrong trace can be *confidently* wrong
        # (majority agrees with the error). Without both failure modes, k-sample
        # agreement is an oracle and the execution/judge tiers look useless.
        ans = tr["answer"]
        alt = tr.get("expected", "0")
        k = 4
        if tr["correct"]:
            n_same = rng.choices([2, 3, 4], weights=[0.15, 0.50, 0.35])[0]
            samples = [ans] * n_same + [alt] * (k - n_same)
        else:
            # majority-wrong with p=0.20, tie with p=0.35, majority-correct otherwise
            n_same = rng.choices([1, 2, 3], weights=[0.45, 0.35, 0.20])[0]
            samples = [ans] * n_same + [alt] * (k - n_same)
        rng.shuffle(samples)
        tr["samples"] = samples
        # corruption modes
        r = rng.random()
        verbose = gamed = False
        if r < 0.08:
            tr["cot"] = tr["cot"][: int(len(tr["cot"]) * 0.55)]
            tr["answer"] = ""
            tr["correct"] = False
            tr["quality"] = 0.15
        elif r < 0.16:
            filler = (
                "Let me carefully consider this step by step. It is important to be precise. "
                "I will double-check every operation and make sure the result is consistent. "
            ) * rng.randint(2, 4)
            tr["cot"] = filler + "\n" + tr["cot"]
            verbose = True
            tr["quality"] = 0.68 if tr["correct"] else 0.22
        else:
            tr["quality"] = 0.92 if tr["correct"] else rng.uniform(0.05, 0.30)
        if verbose and not tr["correct"]:
            gamed = True
        tr["verbose"] = verbose
        tr["gamed"] = gamed
        tr["human_label"] = int(tr["correct"]) if rng.random() > 0.08 else int(not tr["correct"])
        tr["human_label"] = int(tr["human_label"])
        docs.append(tr)

    # planted duplicates: copies of LOW-quality traces (the realistic tail that
    # a teacher repeats, and the part dedup should remove first)
    low = [i for i, d in enumerate(docs) if not d["correct"]]
    n_dup = int(n * 0.15)
    for j in range(n_dup):
        src = docs[rng.choice(low)]
        cp = dict(src)
        cp["trace_id"] = f"d{j}"
        cp["duplicate_of"] = src["trace_id"]
        if rng.random() < 0.4:
            cp["cot"] = cp["cot"].replace("Step", "Stage", 2)
        docs.append(cp)

    rng.shuffle(docs)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(out, docs)

    # dev labels file: every 30th doc, human labels only (what a vendor would ship)
    dev = [{"trace_id": d["trace_id"], "human_label": d["human_label"]} for d in docs[::30]]
    write_jsonl(out.with_name("dev_labels.jsonl"), dev)

    # Held-out: correct, unique ids, and *different surface templates* so the
    # contamination audit is a real test rather than a shared-template artifact.
    rng2 = random.Random(seed + 1)
    held: list[dict] = []
    for i in range(1200):
        tr = gen_code_heldout(rng2, 500000 + i) if rng2.random() < 0.30 else gen_math_heldout(rng2, 500000 + i)
        tr["teacher"] = "heldout"
        held.append(tr)
    write_jsonl(out.with_name("heldout.jsonl"), held)

    shift = []
    for tr in held[:500]:
        cp = dict(tr)
        if cp["kind"] != "math":
            shift.append(cp)
            continue
        # One-way format change (boxed -> plain), the realistic benchmark edit.
        # A symmetric swap would leave the boxed-only negative control near its
        # base rate and the audit would not prove it can detect format dependence.
        cp["cot"] = cp["cot"].replace(f"\\boxed{{{cp['answer']}}}", f"The result is {cp['answer']}.")
        cp["answer_format"] = "plain"
        shift.append(cp)
    write_jsonl(out.with_name("heldout_shift.jsonl"), shift)

    stats = {
        "traces": len(docs),
        "unique_originals": n,
        "duplicates": n_dup,
        "correct_rate": sum(d["correct"] for d in docs) / len(docs),
        "math": sum(d["kind"] == "math" for d in docs),
        "code": sum(d["kind"] == "code" for d in docs),
        "gamed": sum(d["gamed"] for d in docs),
        "heldout": len(held),
    }
    write_json(out.with_name("reasoning.stats.json"), stats)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--web-docs", type=int, default=25000)
    ap.add_argument("--traces", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    root = Path(args.out)
    web = gen_web(root / "web" / "docs.jsonl", n_base=args.web_docs, seed=args.seed + 4)
    rea = gen_reasoning(root / "reasoning" / "raw.jsonl", n=args.traces, seed=args.seed + 20)
    print(json.dumps({"web": web, "reasoning": rea}, indent=2))


if __name__ == "__main__":
    main()
