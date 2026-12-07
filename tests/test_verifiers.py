import pytest

from qpipe.verifiers import (
    CodeVerifier,
    HeuristicVerifier,
    MathVerifier,
    SelfConsistencyVerifier,
    TraceDeduper,
    answers_match,
    ast_is_safe,
    extract_answer,
    normalize_answer,
)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("so the answer is \\boxed{42}", "42"),
        ("blah\nFinal answer: 3/4", "3/4"),
        ("#### 17", "17"),
        ("The result is 128.", "128"),
        ("no answer here at all", None),
    ],
)
def test_extract_answer(text, expected):
    assert extract_answer(text) == expected


def test_normalize_and_match():
    assert normalize_answer(r"$1,000$") == "1000"
    assert answers_match("0.5", "1/2")
    assert answers_match(r"\text{Paris}", "paris")
    assert answers_match("{3,1,2}", "{1,2,3}")
    assert not answers_match("42", "43")
    assert not answers_match("", "0")


def test_heuristics_flag_garbage():
    v = HeuristicVerifier(min_tokens=10)
    good = {"cot": "Step 1: add the numbers. Step 2: divide by two. Answer: 7", "answer": "7"}
    assert v.check(good).passed
    bad = {"cot": "I'm sorry, but I can't help with that.", "answer": ""}
    c = v.check(bad)
    assert not c.passed
    assert "refusal" in c.reasons


def test_repetition_detection():
    v = HeuristicVerifier(max_repetition=0.3, min_tokens=5)
    loop = {"cot": "the same sentence over and over " * 30 + " Answer: 1", "answer": "1"}
    assert "degenerate_repetition" in v.check(loop).reasons


def test_self_consistency():
    v = SelfConsistencyVerifier(k=4, min_agreement=0.5)
    t = {"answer": "12", "samples": ["12", "12", "11", "12"]}
    assert v.check(t).passed
    t2 = {"answer": "12", "samples": ["9", "9", "9", "12"]}
    c = v.check(t2)
    assert not c.passed and "answer_disagrees_with_majority" in c.reasons


def test_math_verifier_uses_reference_not_teacher():
    v = MathVerifier()
    assert v.check({"answer": "1/2", "expected": "0.5"}).passed
    assert not v.check({"answer": "0.51", "expected": "0.5"}).passed


def test_ast_screen():
    ok, why = ast_is_safe("def f(x):\n    return x + 1\n")
    assert ok, why
    ok, why = ast_is_safe("import os\nos.system('echo hi')\n")
    assert not ok and any("import:os" in w for w in why)
    ok, why = ast_is_safe("x = eval('1+1')\n")
    assert not ok


def test_code_verifier_runs_tests():
    v = CodeVerifier(timeout_s=5)
    good = {"code": "def add(a, b):\n    return a + b\n", "tests": ["assert add(1, 2) == 3"]}
    assert v.check(good).passed
    bad = {"code": "def add(a, b):\n    return a - b\n", "tests": ["assert add(1, 2) == 3"]}
    assert not v.check(bad).passed
    hangs = {"code": "while True:\n    pass\n", "tests": ["assert True"]}
    assert not v.check(hangs).passed


def test_trace_deduper_catches_near_duplicate():
    d = TraceDeduper(threshold=0.9, num_perm=64, bands=16, rows=4)
    a = {"problem": "p1", "cot": "Step one add the values and then multiply by the constant factor " * 4}
    b = {"problem": "p1", "cot": "Step one add the values and then multiply by the constant factor " * 4}
    c = {"problem": "p2", "cot": "A completely different line of reasoning about geometry and angles " * 4}
    assert d.check(a).passed
    assert not d.check(b).passed
    assert d.check(c).passed
