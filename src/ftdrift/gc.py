"""Locate and import the GroundCheck library (evidence-grounded-confidence).

Plain-language summary: this project reuses GroundCheck's question suite, prompt
wording, answer matching, model loading and calibration metrics, so results from
both projects are directly comparable. GroundCheck is found through the
`groundcheck_root` config key, the GROUNDCHECK_ROOT environment variable, or a
sibling folder named evidence-grounded-confidence, in that order.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def groundcheck_root(cfg: dict | None = None) -> str:
    cands = [(cfg or {}).get("groundcheck_root"), os.environ.get("GROUNDCHECK_ROOT"),
             os.path.join(os.path.dirname(HERE), "evidence-grounded-confidence")]
    for c in cands:
        if not c:
            continue
        c = c if os.path.isabs(c) else os.path.normpath(os.path.join(HERE, c))
        if os.path.isdir(os.path.join(c, "src", "groundcheck")):
            return c
    raise FileNotFoundError(
        "GroundCheck not found. Clone https://github.com/Racta-1/evidence-grounded-confidence next to this "
        "repository, or set groundcheck_root in the config / GROUNDCHECK_ROOT in the environment.")


def use_groundcheck(cfg: dict | None = None) -> str:
    """Put GroundCheck's src/ on the import path and return its root folder."""
    root = groundcheck_root(cfg)
    src = os.path.join(root, "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    return root
