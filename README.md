# VR-POLICE: Toxicity Analysis and Monitoring for Social-VR Voice Chat

[![tests](https://github.com/qifanzhang2/VR-police-multilingual-toxicity-analysis/actions/workflows/tests.yml/badge.svg)](https://github.com/qifanzhang2/VR-police-multilingual-toxicity-analysis/actions/workflows/tests.yml)

An async pipeline that scores speech-to-text transcripts from social-VR voice chat with a toxicity model, reports per-language toxicity and the words most associated with toxic speech, and raises alerts when a voice room turns toxic. Started at the UCSB Security Lab & ACTION Institute (Apr–Aug 2024).

## Findings

1. **An LLM was not reliable enough to run unchecked in the pipeline.** Over 20 identical runs, 75% of ChatGPT's responses had the requested format and 93% of those agreed with each other, so the current version computes toxic words locally.
2. **Using sentiment as a toxicity proxy overestimates toxicity about 9x.** On 3,000 human-labeled comments (8.0% toxic), the V1 sentiment model flagged 75.6% at 9.4% precision, barely above the base rate. V1's 48% English rate should be read as an upper bound.
3. **The toxicity model is about 7x more precise, but conservative at its default threshold**, missing more than half of toxic comments at 0.5.
4. **A threshold of 0.2 suits alerting.** It is the highest-recall threshold that keeps precision at or above 50%, raising recall from 42.7% to 61.4% with the best F1, and it held on a second, independent sample (50.6% precision, 64.3% recall).

## Versions

- **V1 research scripts** (`research_v1/`): the lab study. Used a sentiment model as a toxicity proxy and ChatGPT to pick out toxic words.
- **`vrpolice` package** (current): a streaming pipeline with a dedicated toxicity model, local word statistics, and per-room alerts, built as the foundation for proactive moderation.

## Lab study (V1, one hour of voice data)

- **5 languages:** Arabic, English, Norwegian, Polish, Portuguese. Transcripts were translated into English before analysis.
- **English:** 1,659 of 3,445 segments flagged (48%) by the sentiment proxy.
- **LLM reliability:** the same statistics and prompt were given to ChatGPT 20 times.

| Check | Result |
|---|---|
| Returned the requested JSON format | 15 of 20 (75%) |
| Valid responses whose frequencies matched locally computed values | 15 of 15 (100%) |
| Valid responses agreeing on the top English words | 14 of 15 (93%) |

## Validation on human-labeled data

`python -m vrpolice.evaluate` scores a random sample of 3,000 comments from the [Civil Comments](https://huggingface.co/datasets/google/civil_comments) test split with both models and compares their flags with human labels. A comment counts as toxic when at least half of its raters labeled it toxic (`toxicity >= 0.5`).

**Sentiment proxy vs. toxicity model** (threshold 0.5, seed 0, 8.0% truly toxic):

| Model | Flagged | Overestimate | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Sentiment (V1) | 75.6% | 9.4x | 9.4% | 88.4% | 0.170 |
| Toxicity | 5.2% | 0.65x | 65.6% | 42.7% | 0.518 |

The sentiment model's scores sit close to 0 or 1, so its results barely change with the threshold (75.6% to 79.5% flagged between 0.5 and 0.1).

**Toxicity model across thresholds** (seed 0):

| Threshold | Flagged | Precision | Recall | F1 |
|---|---|---|---|---|
| 0.1 | 13.7% | 41.2% | 70.1% | 0.519 |
| **0.2** | 9.8% | **50.3%** | **61.4%** | **0.553** |
| 0.3 | 7.6% | 54.6% | 51.9% | 0.532 |
| 0.4 | 6.1% | 59.8% | 45.6% | 0.518 |
| 0.5 | 5.2% | 65.6% | 42.7% | 0.518 |

**Check on a second sample** (seed 1, 7.0% truly toxic) at threshold 0.2: 50.6% precision, 64.3% recall, F1 0.566. The sentiment proxy again flagged 76.8% at 8.1% precision (11x overestimate).

**Choosing a threshold depends on the purpose:**

| Purpose | Threshold | Why |
|---|---|---|
| Alerting moderators (this project) | **0.2** | Highest recall with at least half of flags correct; a missed incident costs more than a false alarm |
| Estimating toxicity rates | about 0.3 | Flags almost exactly the true share (7.6% vs. 8.0%) |
| Automatic penalties | 0.5 or higher | Fewer false positives |

The pipeline uses 0.2 by default. The alert rules add a second layer: a burst alert needs half of a room's last 60 seconds to be toxic, so isolated false positives from the lower threshold rarely trigger one.

## What changed from V1

| | V1 | Current |
|---|---|---|
| Classifier | Sentiment model as a proxy | Toxicity model `unitary/toxic-bert` (multi-label; the "toxic" score is used) |
| Threshold | Not tuned | 0.2, chosen on labeled data and checked on a second sample |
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

## Performance

`benchmarks/batch_size.py` measures how many segments per second the toxicity model scores at different batch sizes, using comments from the Civil Comments test split. Model loading is excluded by a warm-up pass.

```bash
python benchmarks/batch_size.py                              # 2,000 comments; batch sizes 1, 8, 32
python benchmarks/batch_size.py --n 500 --batch-sizes 4 16   # custom
```

| Batch size | Time (s) | Segments/s |
|---|---|---|
| 1 | 19.9 | 100.5 |
| 8 | 13.8 | 144.9 |
| 32 | 13.6 | 146.6 |

Result of `python benchmarks/batch_size.py` (2,000 comments, default options), run on 2026-12-17 on an Apple M3 Max. The script does not set a device; transformers selected the Apple GPU (`mps:0`) automatically, which was checked by printing `pipe.device`. Throughput rises from batch size 1 to 8 and is about the same at 32, so the pipeline's batch size of 32 gives up nothing in throughput.

## Run it

```bash
python -m pip install -r requirements.txt
python -m vrpolice --jsonl examples/sample_transcripts.jsonl
```

The first run downloads the toxicity model. Results go to `outputs/`: `summary.json`, `alerts.json`, and `top_toxic_words.png`.

`examples/sample_transcripts.jsonl` contains **made-up** lines for demonstration: `room1` is a calm conversation and `room2` turns into a burst of insults, so alerts should fire only for `room2`. The lab's voice data is not included because it contains personal information.

Other commands:

```bash
python -m vrpolice --jsonl live.jsonl --follow                       # watch a growing file; Ctrl+C saves results so far
python -m vrpolice --pickle-dir data/capture_20240621_015237/voice   # the lab's capture format
python -m vrpolice.evaluate --n 3000 --threshold 0.2 --seed 1        # reproduce the validation
python -m vrpolice --help                                            # thresholds, window, model
```

## Tests

```bash
python -m pip install -r requirements-dev.txt
pytest
```

The tests use fake models, so they run in under a second without downloading anything, and GitHub Actions runs them on Python 3.10 to 3.12 on every push. They cover per-language counts, batch limits, timed flushing for slow sources, empty segments, recovery when the source fails, burst and severe alerts, window eviction, cooldown, room isolation, word ranking, follow mode, corrupt input files, and the evaluation metrics (precision, recall, F1, and edge cases with no flags or no toxic comments).

## Repository structure

```text
vrpolice/
├── models.py       Segment, ScoredSegment, Alert
├── sources.py      read_jsonl (with follow mode), read_pickle_dir
├── classifier.py   ToxicityModel (Hugging Face) and label-to-score selection
├── analysis.py     Stats (rates, word ranking) and AlertMonitor (sliding windows)
├── pipeline.py     produce, consume, run_pipeline
├── evaluate.py     sentiment vs. toxicity comparison on Civil Comments
└── __main__.py     command line and output files
tests/              pipeline, analysis, source, evaluation, and benchmark-option tests
benchmarks/         batch-size throughput benchmark
examples/           made-up sample transcripts
research_v1/        V1 research scripts behind the lab study results
```

## Limitations and next steps

- **Different domain.** Civil Comments are news comments, not voice chat, and toxic-bert was trained on similar online comments, which favors it here. The numbers show the size of the proxy's error and the threshold trade-off, not the exact accuracy on voice chat.
- **English only.** The model relies on transcripts translated into English; a multilingual model on the original speech would avoid translation effects.
- **Thresholds** were chosen on one sample and checked on one more; labeled voice-chat data would allow tuning them for this setting.
- **Alerts** are logged and saved to a file; a live deployment would send them to moderators.
- **Next:** evaluate the alerts themselves, by building rooms from labeled comments and checking whether bursts are caught and calm rooms stay quiet.
