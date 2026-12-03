import asyncio

import pytest

from tests.conftest import FakeModel, from_list, seg
from vrpolice.analysis import AlertMonitor
from vrpolice.pipeline import run_pipeline


def run(segments, model=None, monitor=None, **kw):
    return asyncio.run(run_pipeline(from_list(segments, **{k: kw.pop(k) for k in ("delay", "fail_after") if k in kw}),
                                    model or FakeModel(), monitor or AlertMonitor(), **kw))


def test_counts_toxic_segments_per_language():
    stats = run([seg(0, "you idiot", "en"), seg(1, "nice shot", "en"),
                 seg(2, "trash player", "pt"), seg(3, "good game", "pt"), seg(4, "hello", "pt")])
    s = stats.summary()
    assert s["en"]["toxic_segments"] == 1 and s["en"]["segments"] == 2
    assert s["pt"]["toxicity_rate"] == pytest.approx(1 / 3, abs=1e-4)


def test_batches_are_capped_at_batch_size():
    model = FakeModel()
    run([seg(i, "hello there") for i in range(70)], model=model, batch_size=32)
    assert model.calls == [32, 32, 6]


def test_slow_source_gets_results_before_batch_fills():
    model = FakeModel()
    run([seg(i, "hello") for i in range(3)], model=model, delay=0.05, max_wait_s=0.01)
    assert len(model.calls) >= 2       # flushed on the timer, not only at the end


def test_empty_segments_are_skipped_and_counted():
    stats = run([seg(0, "  "), seg(1, ""), seg(2, "you idiot")])
    assert stats.total["en"] == 1 and stats.skipped_empty == 2


def test_source_error_does_not_hang():
    with pytest.raises(RuntimeError, match="source failed"):
        asyncio.run(asyncio.wait_for(
            run_pipeline(from_list([seg(i, "hello") for i in range(10)], fail_after=4), FakeModel(), AlertMonitor()),
            timeout=2))


def test_alerts_flow_from_pipeline_to_monitor():
    monitor = AlertMonitor(min_segments=3, severe_threshold=1.0)
    run([seg(0, "you idiot"), seg(1, "stupid"), seg(2, "trash"), seg(3, "hello")], monitor=monitor)
    assert [a.kind for a in monitor.alerts] == ["toxic_burst"]


def test_example_file_alerts_only_for_room2():
    from vrpolice.sources import read_jsonl
    monitor = AlertMonitor()
    asyncio.run(run_pipeline(read_jsonl("examples/sample_transcripts.jsonl"), FakeModel(), monitor))
    assert {a.channel for a in monitor.alerts} == {"room2"}
