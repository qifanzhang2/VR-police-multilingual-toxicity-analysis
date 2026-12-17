import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks.batch_size import parse_args

ROOT = Path(__file__).resolve().parent.parent


def test_defaults():
    args = parse_args([])
    assert args.n == 2000
    assert args.batch_sizes == [1, 8, 32]


def test_custom_options():
    args = parse_args(["--n", "500", "--batch-sizes", "4", "16"])
    assert args.n == 500
    assert args.batch_sizes == [4, 16]


@pytest.mark.parametrize("argv", [["--n", "0"], ["--batch-sizes", "8", "0"], ["--batch-sizes", "-1"]])
def test_rejects_non_positive_values(argv):
    with pytest.raises(SystemExit):
        parse_args(argv)


def test_import_does_not_load_heavy_libraries():
    """CI has no transformers/datasets, so importing the module must not pull them in.
    Runs in a fresh interpreter so other tests cannot affect sys.modules."""
    code = ("import sys, benchmarks.batch_size; "
            "bad = [m for m in ('transformers', 'datasets', 'torch') if m in sys.modules]; "
            "sys.exit(f'loaded: {bad}' if bad else 0)")
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
