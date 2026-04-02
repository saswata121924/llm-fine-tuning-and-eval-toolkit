"""
tests/test_metrics.py
OLFET — Unit tests for the evaluation metrics module
"""

import pytest
from eval.metrics import (
    check_format_compliance,
    compute_rouge,
)


# ---------------------------------------------------------------------------
# ROUGE tests
# ---------------------------------------------------------------------------

def test_rouge_perfect_match():
    preds = ["the cat sat on the mat"]
    refs = ["the cat sat on the mat"]
    scores = compute_rouge(preds, refs)
    assert scores["rougeL"][0] == pytest.approx(1.0, abs=0.01)


def test_rouge_no_overlap():
    preds = ["dogs run fast"]
    refs = ["cats sleep quietly"]
    scores = compute_rouge(preds, refs)
    assert scores["rougeL"][0] < 0.3


def test_rouge_batch():
    preds = ["hello world", "foo bar baz"]
    refs = ["hello world", "completely different"]
    scores = compute_rouge(preds, refs)
    assert len(scores["rougeL"]) == 2
    assert scores["rougeL"][0] > scores["rougeL"][1]


# ---------------------------------------------------------------------------
# Format compliance tests
# ---------------------------------------------------------------------------

CHECKS = [
    {"name": "appropriate_length", "min_words": 5, "max_words": 100},
    {"name": "no_all_caps", "pattern": r"^[A-Z\s]{20,}$", "should_not_match": True},
]


def test_format_compliance_pass():
    responses = ["Thank you for reaching out. I can help you with that issue today."]
    results = check_format_compliance(responses, CHECKS)
    assert results[0] is True


def test_format_compliance_too_short():
    responses = ["OK."]
    results = check_format_compliance(responses, CHECKS)
    assert results[0] is False


def test_format_compliance_all_caps():
    responses = ["HELLO THIS IS AN ALL CAPS RESPONSE WHICH IS NOT ACCEPTABLE"]
    results = check_format_compliance(responses, CHECKS)
    assert results[0] is False


def test_format_compliance_batch():
    responses = [
        "Thank you for reaching out. We'll help you resolve this issue as quickly as possible.",
        "ok",
    ]
    results = check_format_compliance(responses, CHECKS)
    assert results[0] is True
    assert results[1] is False
