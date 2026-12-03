import asyncio

from vrpolice.models import ScoredSegment, Segment

TOXIC_WORDS = {"idiot", "stupid", "trash"}


class FakeModel:
    """Stands in for the real model: 0.95 if the text contains a listed word, else 0.05."""

    def __init__(self, severe_word="kill"):
        self.calls = []
        self.severe_word = severe_word

    def score(self, texts):
        self.calls.append(len(texts))
        out = []
        for t in texts:
            words = set(t.lower().split())
            out.append(0.99 if self.severe_word in words else 0.8 if TOXIC_WORDS & words else 0.05)
        return out


async def from_list(segments, delay=0.0, fail_after=None):
    for i, seg in enumerate(segments):
        if fail_after is not None and i == fail_after:
            raise RuntimeError("source failed")
        if delay:
            await asyncio.sleep(delay)
        yield seg


def seg(i, text, lang="en", channel="room1", t=None):
    t = float(i if t is None else t)
    return Segment(str(i), channel, lang, text, t, t + 1)


def scored(t, toxic, channel="room1", score=None):
    s = Segment(str(t), channel, "en", "x", float(t), float(t))
    return ScoredSegment(s, score if score is not None else (0.8 if toxic else 0.1), toxic)
