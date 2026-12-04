"""The same status and success catalog for both simulator backends."""
from datetime import datetime, timezone
import json
import os

from .config import path, backend_name
from .success_archive import atomic_json, write_catalog


def publish(cfg, **values):
    if int(os.getenv("RANK", "0")) != 0:
        return
    output = path(cfg["output"])
    filename = output / "status.json"
    status = json.loads(filename.read_text()) if filename.exists() else {}
    status.update(schema_version="cadre.status.v1", backend=backend_name(cfg),
        training_pid=os.getpid(), target_updates=cfg["updates"],
        feedback_enabled=cfg["feedback"]["enabled"],
        feedback_every_updates=cfg["feedback"].get("every_updates") if cfg["feedback"]["enabled"] else None,
        record_every_updates=cfg.get("checkpoint_every"),
        world_size=int(os.getenv("WORLD_SIZE", "1")),
        total_environments=int(os.getenv("WORLD_SIZE", "1")) * len(cfg["tasks"]) * cfg["envs_per_task"],
        policy_conditioning=cfg["policy"].get("conditioning", "state_language"),
        hidden_sizes=cfg["policy"]["hidden_sizes"], updated_utc=datetime.now(timezone.utc).isoformat())
    status["popart_enabled"] = cfg.get("popart", {}).get("enabled", True)
    status.update(values)
    if cfg.get("parent_run"):
        status.update(parent_run=str(path(cfg["parent_run"])),
            active_continuation=str(output), active_status=str(filename))
    if cfg.get("success_archive", {}).get("enabled"):
        write_catalog(output)
        status["success_counts"] = json.loads((output / "successes/catalog.json").read_text())["counts"]
    atomic_json(filename, status)
