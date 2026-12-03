import asyncio
import json
import pickle

from vrpolice.classifier import toxicity_from_labels
from vrpolice.sources import read_jsonl, read_pickle_dir


def collect(agen):
    async def go():
        return [s async for s in agen]
    return asyncio.run(go())


def test_jsonl_skips_bad_lines(tmp_path):
    path = tmp_path / "feed.jsonl"
    path.write_text(json.dumps({"channel": "r1", "language": "en", "text": "hi", "start": 2}) + "\n"
                    + "not json\n"
                    + json.dumps({"language": "en", "text": "no channel", "start": 1}) + "\n"
                    + json.dumps({"channel": "r1", "text": "bye", "start": 3, "end": 4}) + "\n")
    segments = collect(read_jsonl(str(path)))
    assert [s.text for s in segments] == ["hi", "bye"]
    assert segments[0].end == 2.0 and segments[1].language == "unknown"


def test_jsonl_follow_picks_up_appended_lines(tmp_path):
    path = tmp_path / "live.jsonl"
    path.write_text(json.dumps({"channel": "r", "text": "first", "start": 0}) + "\n")

    async def go():
        got = []
        reader = read_jsonl(str(path), follow=True, poll_interval=0.01)
        got.append((await reader.__anext__()).text)
        with open(path, "a") as f:                 # the feed grows while we wait
            f.write(json.dumps({"channel": "r", "text": "second", "start": 1}) + "\n")
        got.append((await asyncio.wait_for(reader.__anext__(), timeout=1)).text)
        await reader.aclose()
        return got

    assert asyncio.run(go()) == ["first", "second"]


def test_pickle_dir_reads_captures_and_skips_corrupt_files(tmp_path):
    with open(tmp_path / "cap1.pkl", "wb") as f:
        pickle.dump({"language": "pt", "segments": [{"id": 1, "text": "oi", "start": 0.0, "end": 1.5}]}, f)
    (tmp_path / "broken.pkl").write_bytes(b"not a pickle")
    (tmp_path / "notes.txt").write_text("ignored")
    (s,) = collect(read_pickle_dir(str(tmp_path)))
    assert (s.channel, s.language, s.text, s.end) == ("cap1.pkl", "pt", "oi", 1.5)


def test_toxicity_from_labels_prefers_toxic_label():
    assert toxicity_from_labels({"toxic": 0.2, "insult": 0.9}) == 0.2
    assert toxicity_from_labels({"label_1": 0.7, "label_0": 0.3}) == 0.7
