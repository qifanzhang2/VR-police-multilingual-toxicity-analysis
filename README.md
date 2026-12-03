# VR-POLICE: Toxicity Analysis and Monitoring for Social-VR Voice Chat

[![tests](https://github.com/qifanzhang2/VR-police-multilingual-toxicity-analysis/actions/workflows/tests.yml/badge.svg)](https://github.com/qifanzhang2/VR-police-multilingual-toxicity-analysis/actions/workflows/tests.yml)

An async pipeline that scores speech-to-text transcripts from social-VR voice chat with a toxicity model, reports per-language toxicity and the words most associated with toxic speech, and raises alerts when a voice room turns toxic. Started at the UCSB Security Lab & ACTION Institute (Apr–Aug 2024).

The repository has two versions:

- **V1 research scripts** (`Open_transcript.py`, `Text_calculation.py`, `Analysis_response.py`): the lab study below.
- **`vrpolice` package** (current): a streaming pipeline with a dedicated toxicity model and per-room alerts, built as the foundation for proactive moderation.

## Lab study results (V1, one hour of voice data)

- **5 languages:** Arabic, English, Norwegian, Polish, Portuguese. Transcripts were translated into English before analysis.
- **English:** 1,659 of 3,445 segments flagged (48%). V1 used a *sentiment* model as a toxicity proxy, which overstates toxicity because negative sentiment is broader than toxic speech.
- **LLM reliability:** ChatGPT extracted the top toxic words from the statistics. Over 20 identical runs, 15 (75%) returned valid JSON, all 15 matched locally computed frequencies, and 14 of 15 (93%) agreed on the top English words.

Those two weak points, the sentiment proxy and an LLM step that had to be checked every time, are what the current version replaces.

## What changed

| | V1 | Current |
|---|---|---|
| Classifier | Sentiment model as a proxy | Toxicity model `unitary/toxic-bert` (multi-label; the "toxic" score is used) |
| Toxic words | Picked by ChatGPT, checked by hand | Computed locally: words ranked by how much more often they appear in toxic than non-toxic segments |
| Processing | Read everything, then classify | Reader and classifier run concurrently through a bounded queue; results update running counters |
| Live input | Not possible | `--follow` keeps reading a JSONL file as new lines are appended |
| Alerts | None | Per-room toxic bursts and single severe segments, with a cooldown |
| Failure handling | A bad file or long text could crash or hang a run | Bad lines and corrupt files are skipped; long text is truncated; the consumer is always released |

## How it works

```text
source ─► bounded queue ─► consume: batch ─► model ─► Stats         (per-language rates, word counts)
(JSONL,     (max 100;       (32 segments or  (in a     └► AlertMonitor (last 60 s per room)
 pickles)    backpressure)   0.5 s, whichever  worker
                             comes first)      thread)
```

- **Producer and consumer.** `produce` puts segments on the queue; `consume` takes them off and scores them, so reading and inference overlap. `produce` sends a final `None` from a `finally` block, so the consumer stops even if the source fails.
- **Timed batching.** A batch is scored when it reaches 32 segments, or 0.5 s after the first segment arrived. Full batches keep the model efficient; the timer keeps a slow live feed from waiting.
- **Running statistics.** Each scored segment updates per-language counters and word counts, so memory does not grow with the length of the stream.
- **Toxic words without an LLM.** For each word, the ratio of its share among toxic-segment words to its share among non-toxic-segment words (with +1 smoothing). Common chat words have a ratio near 1; words that mostly appear in toxic speech rank first.
- **Alerts.** Each room keeps its last 60 seconds of segments. A **toxic burst** fires when at least half of them are toxic, once there are at least 5. A **severe segment** fires immediately for a score of 0.9 or more. Each kind is muted for 60 seconds per room after it fires. Rooms use their own clocks.

## Run it

```bash
pip install -r requirements.txt
python -m vrpolice --jsonl examples/sample_transcripts.jsonl
```

The first run downloads the toxicity model. Results go to `outputs/`: `summary.json`, `alerts.json`, and `top_toxic_words.png`.

`examples/sample_transcripts.jsonl` contains **made-up** lines for demonstration: `room1` is a calm conversation and `room2` turns into a burst of insults, so an alert should fire only for `room2`. The lab's voice data is not included because it contains personal information.

Other inputs:

```bash
python -m vrpolice --jsonl live.jsonl --follow                       # watch a growing file; Ctrl+C saves results so far
python -m vrpolice --pickle-dir data/capture_20240621_015237/voice   # the lab's capture format
python -m vrpolice --help                                            # thresholds, window, model
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests use a fake keyword-based model, so they run in under a second without downloading anything, and GitHub Actions runs them on Python 3.10 to 3.12 on every push. They cover per-language counts, batch limits, timed flushing for slow sources, empty segments, recovery when the source fails, burst and severe alerts, window eviction, cooldown, room isolation, word ranking, follow mode, and corrupt input files.

## Repository structure

```text
vrpolice/
├── models.py       Segment, ScoredSegment, Alert
├── sources.py      read_jsonl (with follow mode), read_pickle_dir
├── classifier.py   ToxicityModel (Hugging Face) and label-to-score selection
├── analysis.py     Stats (rates, word ranking) and AlertMonitor (sliding windows)
├── pipeline.py     produce, consume, run_pipeline
└── __main__.py     command line and output files
tests/              pipeline, analysis, and source tests
examples/           made-up sample transcripts
```

## Limitations and next steps

- The model is English-only and relies on translated transcripts; a multilingual model on the original speech would avoid translation effects.
- Thresholds are defaults, not tuned on labeled data.
- Alerts are logged and saved to a file; a live deployment would send them to moderators.
- Results of the current model on the lab data have not been reported.
