from tests.conftest import scored
from vrpolice.analysis import AlertMonitor, Stats, tokenize
from vrpolice.models import ScoredSegment, Segment


def add(stats, text, toxic):
    stats.add(ScoredSegment(Segment("1", "c", "en", text, 0, 0), 0.9 if toxic else 0.1, toxic))


def test_tokenize_drops_stop_words_and_punctuation():
    assert tokenize("You are such an IDIOT!! Noob.") == ["such", "idiot", "noob"]


def test_top_words_rank_toxic_specific_words_above_common_ones():
    stats = Stats()
    for _ in range(5):
        add(stats, "game idiot", True)
        add(stats, "game nice", False)
    words = [w for w, _, _ in stats.top_toxic_words("en")]
    assert words[0] == "idiot" and words.index("game") > 0


def test_top_words_ignore_rare_words():
    stats = Stats()
    add(stats, "idiot idiot weirdword", True)
    assert [w for w, _, _ in stats.top_toxic_words("en", min_count=2)] == ["idiot"]


def test_burst_alert_needs_enough_segments_and_share():
    m = AlertMonitor(window_s=10, rate_threshold=0.5, min_segments=4, cooldown_s=30)
    for t, tox in [(0, False), (1, True), (2, False)]:
        m.check(scored(t, tox))
    assert m.alerts == []                         # only 3 segments so far
    m.check(scored(3, True))
    assert [(a.kind, a.toxic_share) for a in m.alerts] == [("toxic_burst", 0.5)]


def test_old_segments_leave_the_window():
    m = AlertMonitor(window_s=10, rate_threshold=0.6, min_segments=3)
    m.check(scored(0, True))
    m.check(scored(1, True))
    for t in (100, 101, 102):
        m.check(scored(t, False))
    assert m.alerts == []


def test_cooldown_mutes_repeats_then_allows_a_new_alert():
    m = AlertMonitor(window_s=60, rate_threshold=0.5, min_segments=1, cooldown_s=30)
    for t in (0, 5, 40):
        m.check(scored(t, True))
    assert [a.at for a in m.alerts] == [0.0, 40.0]


def test_severe_segment_alerts_right_away():
    m = AlertMonitor(min_segments=100, severe_threshold=0.95)
    m.check(scored(0, True, score=0.99))
    assert [a.kind for a in m.alerts] == ["severe_segment"]


def test_channels_do_not_share_windows():
    m = AlertMonitor(rate_threshold=1.0, min_segments=2)
    m.check(scored(0, True, channel="a"))
    m.check(scored(1, True, channel="b"))
    assert m.alerts == []
