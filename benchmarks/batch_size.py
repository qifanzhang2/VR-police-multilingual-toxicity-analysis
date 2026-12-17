"""Measure model throughput (segments/s) at different batch sizes on Civil Comments."""
import argparse
import time


def positive_int(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return n


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=positive_int, default=2000, help="number of comments to score (default 2000)")
    p.add_argument("--batch-sizes", type=positive_int, nargs="+", default=[1, 8, 32],
                   help="batch sizes to compare (default 1 8 32)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    from datasets import load_dataset        # imported here so importing this module stays light
    from transformers import pipeline

    texts = list(load_dataset("google/civil_comments", split="test").select(range(args.n))["text"])
    pipe = pipeline("text-classification", model="unitary/toxic-bert", top_k=None, function_to_apply="sigmoid")

    pipe(texts[:32], truncation=True)        # warm-up, so model loading isn't counted

    for batch_size in args.batch_sizes:
        start = time.perf_counter()
        pipe(texts, batch_size=batch_size, truncation=True)
        elapsed = time.perf_counter() - start
        print(f"batch_size={batch_size:>2}: {elapsed:6.1f} s, {len(texts) / elapsed:6.1f} segments/s")


if __name__ == "__main__":
    main()