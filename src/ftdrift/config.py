"""Read a run configuration and work out where everything lives.

Plain-language summary: every script takes one YAML file (see configs/). This
file reads it, finds GroundCheck, and returns the run folder
(runs/<run_name>/), where checkpoints, probe outputs, tables and figures go.
"""
from __future__ import annotations

import json
import os

import yaml

from .gc import HERE, use_groundcheck


def load(path: str):
    cfg = yaml.safe_load(open(path))
    gc_root = use_groundcheck(cfg)
    run_dir = os.path.join(HERE, "runs", cfg["run_name"])
    os.makedirs(run_dir, exist_ok=True)
    return cfg, gc_root, run_dir


def read_probe(run_dir: str):
    p = os.path.join(run_dir, "probe_set.json")
    if not os.path.exists(p):
        raise FileNotFoundError(f"{p} missing: run code/01_build_probe.py first")
    return json.load(open(p))
