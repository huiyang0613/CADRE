"""Portable task/config loading shared by CADRE tools and training."""
from __future__ import annotations


import hashlib
import json
import os
from pathlib import Path

ROOT = Path(os.environ.get("CADRE_ROOT", Path(__file__).resolve().parents[1])).resolve()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def content_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def project_path(value):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def resolve_output(value):
    candidate = Path(value)
    candidate = candidate if candidate.is_absolute() else ROOT / candidate
    configured = os.environ.get("CADRE_RUN_ROOT")
    allowed = Path(configured).absolute() if configured else ROOT / "runs"
    # Resolve existing ancestors without permitting an alias into another run.
    for parent in (candidate, *candidate.parents):
        if parent.is_symlink():
            raise ValueError("Runtime artifact paths cannot contain symlinks")
    resolved = candidate.resolve()
    if not resolved.is_relative_to(allowed.resolve()):
        raise ValueError("Artifact is outside the configured runtime namespace")
    return resolved


def _merge(base, override):
    result = dict(base)
    for key, value in override.items():
        result[key] = _merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else value
    return result


def _experiment_config(path, seen=()):
    path = project_path(path)
    if path in seen:
        raise ValueError("Experiment inheritance cycle")
    cfg = read_json(path)
    parent = cfg.pop("extends", None)
    return _merge(_experiment_config(parent, (*seen, path)), cfg) if parent else cfg
