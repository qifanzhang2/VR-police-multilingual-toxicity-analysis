"""Command-line entry point.

Analyze the included example transcripts:
    python -m vrpolice --jsonl examples/sample_transcripts.jsonl

Watch a transcript file that keeps growing (Ctrl+C to stop):
    python -m vrpolice --jsonl live.jsonl --follow

Analyze the lab's pickle captures:
    python -m vrpolice --pickle-dir data/capture_20240621_015237/voice
"""
import argparse
import asyncio
import json
import logging
import os
from dataclasses import asdict

import matplotlib
matplotlib.use("Agg")                    # charts are saved to files; no screen needed
import matplotlib.pyplot as plt  # noqa: E402

from vrpolice.analysis import AlertMonitor, Stats  # noqa: E402
from vrpolice.classifier import DEFAULT_MODEL, ToxicityModel  # noqa: E402
from vrpolice.pipeline import run_pipeline  # noqa: E402
from vrpolice.sources import read_jsonl, read_pickle_dir  # noqa: E402


def save_outputs(stats, monitor, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    summary = stats.summary()
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(out_dir, "alerts.json"), "w") as f:
        json.dump([asdict(a) for a in monitor.alerts], f, indent=2)

    langs = [l for l in summary if summary[l]["top_toxic_words"]]
    if langs:
        fig, axes = plt.subplots(len(langs), 1, figsize=(7, 1.8 * len(langs) + 0.8), squeeze=False)
        for ax, lang in zip(axes[:, 0], langs):
            words = summary[lang]["top_toxic_words"][::-1]
            ax.barh([w["word"] for w in words], [w["count"] for w in words], color="tab:red")
            ax.set_title(f"{lang}: {summary[lang]['toxicity_rate']:.0%} of {summary[lang]['segments']} "
                         "segments toxic", loc="left", fontsize=10)
        fig.suptitle("Words most over-represented in toxic segments")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "top_toxic_words.png"), dpi=150)
        plt.close(fig)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--jsonl", help="JSONL transcript file")
    src.add_argument("--pickle-dir", help="directory of the lab's .pkl captures")
    p.add_argument("--follow", action="store_true", help="keep reading new lines from --jsonl")
    p.add_argument("--output", default="outputs")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--threshold", type=float, default=0.5, help="score at which a segment counts as toxic")
    p.add_argument("--window", type=float, default=60.0, help="alert window in seconds")
    p.add_argument("--rate-threshold", type=float, default=0.5, help="toxic share of a window that raises an alert")
    p.add_argument("--min-segments", type=int, default=5, help="segments needed in a window before alerting")
    p.add_argument("--severe-threshold", type=float, default=0.9, help="single-segment score that raises an alert")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    source = read_jsonl(args.jsonl, follow=args.follow) if args.jsonl else read_pickle_dir(args.pickle_dir)
    monitor = AlertMonitor(window_s=args.window, rate_threshold=args.rate_threshold,
                           min_segments=args.min_segments, severe_threshold=args.severe_threshold)
    stats = Stats()                      # created here so results so far are saved after Ctrl+C
    try:
        asyncio.run(run_pipeline(source, ToxicityModel(args.model), monitor, args.threshold, stats=stats))
    except KeyboardInterrupt:
        logging.info("Stopped by user; saving results so far")
    summary = save_outputs(stats, monitor, args.output)
    print(json.dumps(summary, indent=2))
    logging.info("%d alert(s). Results saved to %s/", len(monitor.alerts), args.output)


if __name__ == "__main__":
    main()
