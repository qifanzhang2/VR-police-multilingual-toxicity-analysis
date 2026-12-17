# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
python -m pip install -r requirements.txt        # runtime (torch, transformers, datasets, matplotlib)
python -m pip install -r requirements-dev.txt    # tests only (pytest, matplotlib); no torch needed
pytest                                           # all tests (pythonpath/testpaths set in pyproject.toml)
pytest tests/test_pipeline.py::test_name         # single test

python -m vrpolice --jsonl examples/sample_transcripts.jsonl   # run pipeline; writes outputs/summary.json, alerts.json, top_toxic_words.png
python -m vrpolice --jsonl live.jsonl --follow                 # tail a growing JSONL file; Ctrl+C saves results
python -m vrpolice --pickle-dir <dir>                          # lab capture format
python -m vrpolice.evaluate --n 3000 --threshold 0.2 --seed 1  # sentiment vs. toxicity on Civil Comments (downloads data/models)
python benchmarks/batch_size.py --n 2000 --batch-sizes 1 8 32  # throughput by batch size (downloads data/models; both options optional)
```

CI (`.github/workflows/tests.yml`) runs `pytest -q` on Python 3.10–3.12 using only `requirements-dev.txt`, so code imported by tests must not import torch/transformers at module level.

## Architecture

Async streaming pipeline in the `vrpolice` package: `source → bounded asyncio.Queue (max 100) → consume (batch → model → Stats + AlertMonitor)`.

- `sources.py`: async generators `read_jsonl` (supports follow mode, skips bad lines) and `read_pickle_dir` (skips corrupt files). Yield `Segment`s.
- `pipeline.py`: `produce` always sends a final `None` from a `finally` so the consumer is released even if the source fails. `consume` batches up to 32 segments or 0.5 s after the first one arrives, and runs the model in a worker thread.
- `classifier.py`: `ToxicityModel` wraps Hugging Face `unitary/toxic-bert` (multi-label; only the "toxic" score is used). The model interface is just `score(texts) -> list[float]`, which is what tests fake.
- `analysis.py`: `Stats` keeps running per-language counters and word counts (memory is constant in stream length); toxic words are ranked locally by smoothed toxic/non-toxic frequency ratio (no LLM). `AlertMonitor` keeps a per-room 60 s sliding window using each room's own clock (segment timestamps, not wall time); "burst" alert = ≥50% toxic with ≥5 segments, "severe" = score ≥0.9; each kind has a 60 s per-room cooldown.
- `models.py`: `Segment`, `ScoredSegment`, `Alert` dataclasses.
- `evaluate.py`: compares V1 sentiment proxy and the toxicity model against Civil Comments human labels (toxic = `toxicity >= 0.5`).
- `research_v1/`: legacy lab-study scripts (sentiment proxy + ChatGPT word picking); not part of the package.

Default toxicity threshold is 0.2, chosen from labeled-data validation (see README); changing it affects the alert trade-off, not just reporting.

## Testing conventions

`tests/conftest.py` provides `FakeModel` (0.8 for words idiot/stupid/trash, 0.99 for "kill", else 0.05), `from_list` (async source, optional delay / `fail_after`), and `seg`/`scored` builders. Tests never download a model; use these fakes for new tests.

## Notes

- `outputs/` holds generated results; `examples/sample_transcripts.jsonl` is made-up data (real lab voice data is excluded for privacy).
- Transcripts are assumed translated to English before scoring.

## Rules

- Tests must not download models or data; use the fake models in `tests/conftest.py`.
- Keep `transformers` and `datasets` imports inside functions so CI runs without them.
- Never change numbers in `README.md` unless they come from a command that was actually run; say which command.
- Do not commit `outputs/`, `data/`, or `__pycache__/`.
- Explain any change to `vrpolice/pipeline.py` before making it.
