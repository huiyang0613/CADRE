"""Append-only evidence and exact manifests; no online reward edits."""
from __future__ import annotations

import json
from pathlib import Path
import time
import torch


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


class EvidenceWriter:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.handles = {}

    def append(self, stream, record):
        if stream not in self.handles:
            self.handles[stream] = (self.root / (stream + ".jsonl")).open("a", encoding="utf-8")
        self.handles[stream].write(json.dumps({"wall_time": time.time(), **record}, allow_nan=False) + "\n")
        self.handles[stream].flush()

    def close(self):
        for handle in self.handles.values():
            handle.close()


def checkpoint(path, agent, ppo, config, manifest, update, *, rng_states=None):
    torch.save({"schema_version": "cadre.checkpoint.v1", "agent": agent.state_dict(),
                "optimizer": ppo.optimizer.state_dict(), "config": config, "manifest": manifest,
                "update": update, "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_states": torch.cuda.get_rng_state_all(), "environment_rng_states": rng_states}, path)
