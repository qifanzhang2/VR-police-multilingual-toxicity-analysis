"""Transcript sources. Each is an async generator of Segments, so the pipeline does not care
whether segments come from a finished file or a feed that keeps growing."""
import asyncio
import json
import logging
import os
import pickle

from vrpolice.models import Segment

log = logging.getLogger(__name__)


async def read_jsonl(path, follow=False, poll_interval=0.5):
    """One JSON object per line: {"channel", "language", "text", "start", "end", "id"}.

    With follow=True the reader keeps waiting for new lines, like `tail -f`, which lets the
    pipeline monitor a live transcript feed. Bad lines are logged and skipped."""
    with open(path, encoding="utf-8") as f:
        line_no = 0
        while True:
            line = await asyncio.to_thread(f.readline)
            if not line:
                if not follow:
                    return
                await asyncio.sleep(poll_interval)
                continue
            line_no += 1
            if not line.strip():
                continue
            try:
                d = json.loads(line)
                yield Segment(str(d.get("id", line_no)), str(d["channel"]), str(d.get("language", "unknown")),
                              str(d["text"]), float(d["start"]), float(d.get("end", d["start"])))
            except (ValueError, KeyError, TypeError) as exc:
                log.warning("Skipping line %d of %s: %s", line_no, path, exc)


async def read_pickle_dir(directory):
    """The lab's capture format: one .pkl per capture with "language" and a list of
    {"id", "text", "start", "end"} under "segments". Only load pickles you trust."""
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"Input directory not found: {directory}")
    for name in sorted(os.listdir(directory)):
        if not name.endswith(".pkl"):
            continue
        path = os.path.join(directory, name)
        try:
            content = await asyncio.to_thread(_load_pickle, path)
        except Exception as exc:        # one corrupt file should not stop the run
            log.error("Could not read %s: %s", path, exc)
            continue
        for seg in content.get("segments", []):
            yield Segment(str(seg.get("id", "")), name, content.get("language", "unknown"),
                          seg.get("text", ""), float(seg.get("start", 0.0)), float(seg.get("end", 0.0)))


def _load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)
