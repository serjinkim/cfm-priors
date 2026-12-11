"""Where runs, logs, and eval sets live.

The data root is $CPFN_DATA, default ./data (relative to the working directory). Runs, logs and
eval sets are written under it, never into the source tree.
"""

import os
from pathlib import Path

DEFAULT_ROOT = "data"


def data_root() -> Path:
    # an empty CPFN_DATA counts as unset
    return Path(os.environ.get("CPFN_DATA") or DEFAULT_ROOT).expanduser()


def runs_dir() -> Path:
    return data_root() / "runs"


def logs_dir() -> Path:
    return data_root() / "logs"


def evalsets_dir() -> Path:
    return data_root() / "evalsets"


def run_dir(run_name: str, seed: int) -> Path:
    """$CPFN_DATA/runs/<run_name>/seed<seed>/."""
    return runs_dir() / run_name / f"seed{seed}"
