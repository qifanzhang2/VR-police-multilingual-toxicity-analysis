"""Async producer-consumer pipeline: source -> bounded queue -> batched model calls -> stats and alerts."""
import asyncio
import logging

from vrpolice.analysis import Stats
from vrpolice.models import ScoredSegment

log = logging.getLogger(__name__)
DONE = None              # the producer puts this on the queue when the source is exhausted


async def produce(source, queue):
    try:
        async for segment in source:
            await queue.put(segment)       # waits here when the queue is full (backpressure)
    finally:
        await queue.put(DONE)              # sent even if the source fails, so the consumer never hangs


async def consume(queue, model, stats, monitor, threshold, batch_size, max_wait_s):
    """Collect segments into batches and score them. A batch is sent when it is full, when the
    source ends, or when `max_wait_s` passes with segments waiting, so a slow live feed still gets
    results within about half a second instead of waiting for 32 segments."""
    batch, finished = [], False
    while not finished:
        try:
            item = await asyncio.wait_for(queue.get(), timeout=max_wait_s if batch else None)
        except asyncio.TimeoutError:
            item = "flush"
        if item is DONE:
            finished = True
        elif item != "flush":
            if item.text.strip():
                batch.append(item)
            else:
                stats.skipped_empty += 1
            if len(batch) < batch_size:
                continue
        if batch:
            scores = await asyncio.to_thread(model.score, [s.text for s in batch])   # keep the event loop free
            for seg, score in zip(batch, scores):
                scored = ScoredSegment(seg, score, score >= threshold)
                stats.add(scored)
                for alert in monitor.check(scored):
                    log.warning("ALERT %s channel=%s t=%.0fs toxic_share=%.2f", alert.kind, alert.channel,
                                alert.at, alert.toxic_share)
            batch = []


async def run_pipeline(source, model, monitor, threshold=0.5, batch_size=32, max_wait_s=0.5, queue_size=100,
                       stats=None):
    """Run until the source is exhausted. Pass in `stats` to keep partial results if the run is stopped."""
    queue = asyncio.Queue(maxsize=queue_size)
    stats = stats if stats is not None else Stats()
    await asyncio.gather(produce(source, queue),
                         consume(queue, model, stats, monitor, threshold, batch_size, max_wait_s))
    return stats
