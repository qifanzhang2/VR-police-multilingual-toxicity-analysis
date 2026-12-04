import pytest
from vrpolice.evaluate import binary_metrics,compare
 
def test_typical_case():
    # 10 comments, 2 truly toxic; the model flags 4: 1 hit, 3 false alarms, 1 miss
    labels = [1, 1, 0, 0, 0, 0, 0, 0, 0, 0]
    flags = [1, 0, 1, 1, 1, 0, 0, 0, 0, 0]
    m = binary_metrics(labels, flags)
 
    assert m["truepositives"] == 1
    assert m["falsepositives"] == 3
    assert m["falsenegatives"] == 1
    assert m["precision"] == pytest.approx(0.25)        # 1 / (1 + 3)
    assert m["recall"] == pytest.approx(0.5)            # 1 / (1 + 1)
    assert m["f1_score"] == pytest.approx(0.3333, abs=1e-4)   # 2 * 0.25 * 0.5 / 0.75
    assert m["flag_ratio"] == pytest.approx(0.4)        # 4 / 10
    assert m["toxic_ratio"] == pytest.approx(0.2)       # 2 / 10
    assert m["times_greater"] == pytest.approx(2.0)     # flags 4 comments for 2 toxic ones
 
 
def test_model_flags_nothing():
    m = binary_metrics([1, 0, 1, 0], [0, 0, 0, 0])
    assert m["precision"] == 0.0                         # no flags, so no division by zero
    assert m["recall"] == 0.0
    assert m["f1_score"] == 0
    assert m["times_greater"] == 0.0
 
 
def test_no_toxic_comments_in_data():
    m = binary_metrics([0, 0, 0, 0], [1, 0, 1, 0])
    assert m["recall"] == 0.0                            # nothing to find
    assert m["precision"] == 0.0                         # every flag is a false alarm
    assert m["times_greater"] is None                    # cannot divide by a true rate of 0
 
 
def test_all_zeros_does_not_crash():
    m = binary_metrics([0, 0, 0], [0, 0, 0])
    assert m["precision"] == 0.0 and m["recall"] == 0.0 and m["f1_score"] == 0
    assert m["times_greater"] is None
 
 
def test_perfect_model():
    m = binary_metrics([1, 0, 1, 0], [1, 0, 1, 0])
    assert m["precision"] == 1.0 and m["recall"] == 1.0 and m["f1_score"] == 1.0
    assert m["times_greater"] == 1.0                     # flags exactly as many as are toxic


class FixedModel:
    """A stand-in model that returns preset scores, so no real model is needed."""
 
    def __init__(self, scores):
        self.scores = scores
        self.seen = None
 
    def score(self, texts):
        self.seen = list(texts)
        return self.scores
 
 
def test_compare_scores_each_model_and_applies_threshold():
    texts = ["a", "b", "c", "d"]
    labels = [1, 0, 0, 0]
    broad = FixedModel([0.9, 0.8, 0.7, 0.1])     # flags 3, only 1 is toxic
    strict = FixedModel([0.9, 0.1, 0.1, 0.1])    # flags only the toxic one
    results = compare(texts, labels, {"broad": broad, "strict": strict})
 
    assert set(results) == {"broad", "strict"}
    assert results["broad"]["precision"] == pytest.approx(1 / 3)
    assert results["broad"]["times_greater"] == 3.0
    assert results["strict"]["precision"] == 1.0
    assert results["strict"]["times_greater"] == 1.0
 
 
def test_compare_gives_every_model_the_same_texts():
    texts = ["x", "y"]
    m1, m2 = FixedModel([0.1, 0.1]), FixedModel([0.9, 0.9])
    compare(texts, [0, 1], {"m1": m1, "m2": m2})
    assert m1.seen == texts and m2.seen == texts
 
 
def test_score_equal_to_threshold_counts_as_flagged():
    results = compare(["x"], [1], {"m": FixedModel([0.5])}, threshold=0.5)
    assert results["m"]["truepositives"] == 1
 