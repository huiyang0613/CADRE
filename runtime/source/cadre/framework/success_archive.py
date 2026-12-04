"""Lossless, bounded-memory capture of native successes from every world.

No sampling or retention cap. A horizon-sized tensor ring retains the prefix
before success, across PPO updates and asynchronous resets. Only successful
prefixes are copied to CPU and committed. Videos use recorded physical poses,
not a new policy rollout. Recording is read-only with respect to the simulator.
"""
from __future__ import annotations

import copy
import gzip
import json
import os
from pathlib import Path
import uuid

import torch

from .config import digest, native_namespace, path, backend_name


def atomic_json(filename, value):
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    temporary = filename.with_name(filename.name + f".{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(filename)


class TensorTree:
    """Pack batched tensor leaves together; preserve types, keys and constants."""
    def __init__(self, example, n):
        self.n, self.leaves, self.width = n, [], 0

        def visit(value, keys=()):
            if isinstance(value, dict):
                return {"dict": [(k, visit(v, (*keys, k))) for k, v in value.items()]}
            if isinstance(value, (list, tuple)):
                return {"sequence": [visit(v, (*keys, i)) for i, v in enumerate(value)],
                        "tuple": isinstance(value, tuple)}
            if torch.is_tensor(value):
                static = not value.ndim or (keys[-1:] == ("half_size",) and value.ndim == 1)
                if static:
                    return {"constant": value.detach().cpu().tolist()}
                if value.shape[0] != n:
                    raise ValueError(f"Unrecognized unbatched tensor at {keys}: {value.shape}")
                width = value[0].numel()
                node = {"offset": self.width, "width": width, "shape": list(value.shape[1:]),
                        "dtype": str(value.dtype).removeprefix("torch.")}
                self.leaves.append((keys, node))
                self.width += width
                return node
            return {"constant": copy.deepcopy(value)}

        self.schema = visit(example)

    def pack(self, value):
        columns = []
        for keys, node in self.leaves:
            leaf = value
            for key in keys:
                leaf = leaf[key]
            if list(leaf.shape) != [self.n, *node["shape"]]:
                raise ValueError(f"Archive tensor shape changed at {keys}")
            columns.append(leaf.detach().reshape(self.n, -1).float())
        return torch.cat(columns, -1)


def unpack_tree(schema, flat):
    if "dict" in schema:
        return {tuple(k) if isinstance(k, list) else k: unpack_tree(v, flat) for k, v in schema["dict"]}
    if "sequence" in schema:
        values = [unpack_tree(v, flat) for v in schema["sequence"]]
        return tuple(values) if schema["tuple"] else values
    if "constant" in schema:
        return schema["constant"]
    values = flat[schema["offset"]:schema["offset"] + schema["width"]]
    return values.to(getattr(torch, schema["dtype"])).reshape(schema["shape"]).tolist()


def portable_packed_state(schema, flat):
    state = unpack_tree(schema, flat)
    for key in ("contacts", "support_contacts", "native_contacts"):
        if key in state:
            state[key] = [list(pair) for pair, flag in state[key].items() if flag]
    return state


def physical_state(group):
    if hasattr(group, "physical_snapshot"):
        return group.physical_snapshot()
    parts, layout = [], []
    for kind, assets in (("articulation", group.scene.articulations), ("rigid", group.scene.rigid_objects)):
        for name, asset in assets.items():
            root = asset.data.root_state_w.clone()
            root[:, :3] -= group.scene.env_origins
            joints = asset.num_joints if kind == "articulation" else 0
            parts.extend([root, asset.data.joint_pos, asset.data.joint_vel] if joints else [root])
            layout.append({"name": name, "kind": kind, "joints": joints})
    return torch.cat(parts, -1), layout


class EpisodeRing:
    def __init__(self, horizon, state, physical, observations, device=None):
        self.capacity, self.n, self.clock = horizon + 1, len(observations), 0
        # A large scene's full-horizon ring can exceed the simulator card; "cpu" keeps it in pinned host memory.
        self.device = device
        self.tree = TensorTree(state, self.n)
        self.info_tree = None
        self.lengths = [0] * self.n
        self.saved = [False] * self.n
        self.initial_success = [False] * self.n
        self.serial = [0] * self.n
        self.tensors = {}
        for key, value in (("states", self.tree.pack(state)), ("physical_states", physical),
                           ("observations", observations)):
            self.tensors[key] = self._empty(value)
            self.tensors[key][0].copy_(value.detach())

    def _empty(self, value):
        if self.device is None:
            return value.new_empty((self.capacity, *value.shape))
        return torch.empty((self.capacity, *value.shape), dtype=value.dtype, device=self.device,
                           pin_memory=self.device == "cpu" and torch.cuda.is_available())

    def reset(self, indices, state, physical, observations, initial_success):
        slot = self.clock % self.capacity
        for key, value in (("states", self.tree.pack(state)), ("physical_states", physical),
                           ("observations", observations)):
            target = self.tensors[key]
            rows = torch.as_tensor(indices, device=value.device)
            target[slot, rows.to(target.device)] = value[rows].detach().to(target.device)
        for ei in indices:
            self.lengths[ei], self.saved[ei] = 0, False
            self.initial_success[ei] = bool(initial_success[ei])
            self.serial[ei] += 1

    def step(self, state, physical, observations, info, actions, success, terminated, truncated,
             update, policy_update, active):
        self.clock += 1
        slot = self.clock % self.capacity
        if self.info_tree is None:
            self.info_tree = TensorTree(info, self.n)
        values = {"states": self.tree.pack(state), "physical_states": physical,
                  "observations": observations, "reward_details": self.info_tree.pack(info),
                  "policy_actions": actions, "native_success": success,
                  "terminated": terminated, "truncated": truncated,
                  "updates": torch.full((self.n,), update, dtype=torch.int64, device=actions.device),
                  "policy_updates": torch.full((self.n,), policy_update, dtype=torch.int64, device=actions.device)}
        for key, value in values.items():
            if key not in self.tensors:
                self.tensors[key] = self._empty(value)
            self.tensors[key][slot].copy_(value.detach())
        hits = []
        for ei, (enabled, won) in enumerate(zip(active, success.tolist())):
            if not enabled:
                continue
            self.lengths[ei] += 1
            if self.lengths[ei] >= self.capacity:
                raise RuntimeError("Success archive would lose an episode prefix; reset was not reported")
            if won and not self.saved[ei]:
                hits.append(ei)
        return hits

    def extract(self, ei):
        steps = self.lengths[ei]
        slots = [(self.clock - steps + t) % self.capacity for t in range(steps + 1)]
        return {key: values[slots if key in ("states", "physical_states", "observations") else slots[1:], ei]
                .detach().cpu().clone() for key, values in self.tensors.items()}


class SuccessArchive:
    def __init__(self, runtime, spec, output, *, rank, mode, checkpoint=None, checkpoint_writer=None):
        self.runtime, self.spec, self.rank, self.mode = runtime, spec, rank, mode
        self.root = Path(output) / "successes"
        self.session = uuid.uuid4().hex
        self.folder = self.root / mode / f"rank_{rank:02d}" / self.session
        self.folder.mkdir(parents=True, exist_ok=False)
        self.checkpoint, self.checkpoint_writer = checkpoint, checkpoint_writer
        self.archived, self.rings, self.layouts = 0, [], []
        options = runtime.cfg.get("success_archive", {})
        self.selection = options.get("selection", "all")
        # bounded_v1 caps training successes per rank and evaluation window; evaluation keeps all.
        self.limit = options["training_per_window"] if self.selection == "bounded_v1" and mode == "training" else None
        self.window, self.window_count, self.skipped = None, 0, 0
        self.reset_all()

    def snapshot(self, group):
        state = dict(group.bridge.snapshot())
        if hasattr(group, "native_goals"):
            state["native_contacts"] = group.native_goals.contacts()
        return state

    def reset_all(self):
        self.rings, self.layouts = [], []
        descriptors = {g.task["task_id"]: g.bridge.descriptor for g in self.runtime.groups}
        self.descriptor_hash = digest(descriptors)
        self.descriptor_file = self.root / "versions" / (self.descriptor_hash + ".json")
        if not self.descriptor_file.exists():
            atomic_json(self.descriptor_file, descriptors)
        for group in self.runtime.groups:
            state = self.snapshot(group)
            physical, layout = physical_state(group)
            ring = EpisodeRing(self.runtime.cfg["horizon"], state, physical,
                               group.bridge.observations(self.spec, state),
                               device=self.runtime.cfg.get("success_archive", {}).get("ring_device"))
            ring.initial_success = self.native(group, state).tolist()
            self.rings.append(ring)
            self.layouts.append(layout)
        self.publish()

    @staticmethod
    def native(group, state):
        return group.native_success(state) if hasattr(group, "native_goals") else group.native_success()

    def reset_done(self, result):
        offset = 0
        for group, ring in zip(self.runtime.groups, self.rings):
            done = (result["terminated"] | result["truncated"])[offset:offset + group.num_envs]
            indices = done.nonzero().flatten().tolist()
            if indices:
                state = self.snapshot(group)
                physical, _ = physical_state(group)
                ring.reset(indices, state, physical, group.bridge.observations(self.spec, state),
                           self.native(group, state).tolist())
            offset += group.num_envs

    def observe(self, result, actions, update, active=None):
        offset, count = 0, 0
        for gi, (group, ring) in enumerate(zip(self.runtime.groups, self.rings)):
            part = slice(offset, offset + group.num_envs)
            physical, _ = physical_state(group)
            success = result.get("native_success_instant", result["success"])[part]
            hits = ring.step(result["states"][gi], physical, result["terminal_observations"][part],
                result["info"][gi], actions[part], success, result["terminated"][part], result["truncated"][part],
                update, update - 1 if self.mode == "training" else update,
                [True] * group.num_envs if active is None else active[part].tolist())
            for ei in hits:
                ring.saved[ei] = True
                if self.limit is not None:
                    window = (update - 1) // self.runtime.cfg["eval_every"]
                    if window != self.window:
                        self.window, self.window_count = window, 0
                    if self.window_count >= self.limit:
                        self.skipped += 1
                        continue
                    self.window_count += 1
                self.commit(gi, ei, update)
                count += 1
            offset += group.num_envs
        return count

    def commit(self, gi, ei, update):
        group, ring = self.runtime.groups[gi], self.rings[gi]
        tensors = ring.extract(ei)
        stem = f"update_{update:06d}_task_{gi:03d}_env_{ei:04d}_episode_{ring.serial[ei]:06d}_{ring.clock:09d}"
        checkpoint = self.checkpoint
        if self.checkpoint_writer:
            checkpoint = self.root / "policies" / f"rank_{self.rank:02d}" / self.session / f"update_{update-1:06d}.pt"
            if not checkpoint.exists():
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                self.checkpoint_writer(checkpoint, update - 1)
        record = {"schema_version": "cadre.success.v1", "backend": backend_name(self.runtime.cfg), "id": stem, "session": self.session,
            "mode": self.mode, "rank": self.rank, "task_index": gi, "task_id": group.task["task_id"],
            "environment_index": ei, "episode_index": ring.serial[ei], "steps": ring.lengths[ei],
            "init_index": group.initial_id(ei) if hasattr(group, "initial_id") else None,
            "first_update": int(tensors["updates"][0]), "success_update": update,
            "native_success": True, "native_success_at_initialization": ring.initial_success[ei],
            "native_success_namespace": native_namespace(self.runtime.cfg),
            "native_contract": group.native_goals.metadata() if hasattr(group, "native_goals") else None,
            "descriptor_hash": self.descriptor_hash, "descriptors": str(self.descriptor_file),
            "success_policy_checkpoint": str(checkpoint) if checkpoint else None,
            "policy_attribution": "Each action records its policy update; checkpoint is the policy at success, not necessarily at episode start.",
            "control_dt": group.step_dt, "trajectory": stem + ".pt", "readable_trajectory": stem + ".jsonl.gz",
            "video": stem + ".mp4", "video_status": "pending",
            "capture": "all native-success prefixes, full control-step history before reset, no subsampling"}
        payload = {"schema_version": "cadre.physical_replay.v1", "backend": backend_name(self.runtime.cfg), "metadata": record,
                   "layout": self.layouts[gi], "state_schema": ring.tree.schema,
                   "reward_schema": ring.info_tree.schema, **tensors}
        temporary = self.folder / (stem + ".pt.tmp")
        torch.save(payload, temporary)
        temporary.replace(self.folder / record["trajectory"])
        temporary = self.folder / (stem + ".jsonl.gz.tmp")
        with gzip.open(temporary, "wt") as stream:
            for step in range(record["steps"] + 1):
                row = {"task_id": record["task_id"], "control_step": step,
                       "state": portable_packed_state(ring.tree.schema, tensors["states"][step]),
                       "observation": tensors["observations"][step].tolist(),
                       "native_success_namespace": record["native_success_namespace"]}
                if step:
                    action = tensors["policy_actions"][step-1]
                    clipped = action.clamp(-1, 1).tolist()
                    simulator = clipped.copy()
                    simulator[-1] *= -1
                    details = unpack_tree(ring.info_tree.schema, tensors["reward_details"][step-1])
                    row.update(policy_action=action.tolist(), action=clipped, simulator_action=simulator,
                        update=int(tensors["updates"][step-1]), policy_update=int(tensors["policy_updates"][step-1]),
                        native_success=bool(tensors["native_success"][step-1]),
                        terminated=bool(tensors["terminated"][step-1]), truncated=bool(tensors["truncated"][step-1]),
                        reward=details["reward"], interpreter=details)
                else:
                    row["native_success"] = record["native_success_at_initialization"]
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        temporary.replace(self.folder / record["readable_trajectory"])
        # The manifest is the commit marker. Readers ignore incomplete writes.
        atomic_json(self.folder / (stem + ".json"), record)
        with (self.folder / "index.jsonl").open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        self.archived += 1
        self.publish()

    def publish(self):
        atomic_json(self.folder / "status.json", {"schema_version": "cadre.success_capture.v1", "backend": backend_name(self.runtime.cfg),
            "session": self.session, "mode": self.mode, "rank": self.rank, "pid": os.getpid(),
            "archived_successes": self.archived, "descriptor_hash": self.descriptor_hash,
            "environments": sum(r.n for r in self.rings), "horizon": self.runtime.cfg["horizon"],
            "selection": self.selection, "training_per_window": self.limit, "skipped_successes": self.skipped,
            "buffer_bytes": sum(t.numel()*t.element_size() for r in self.rings for t in r.tensors.values())})


def committed_records(root):
    for mode in ("training", "evaluation"):
        for filename in sorted((Path(root) / mode).glob("rank_*/*/update_*.json")):
            yield filename, json.loads(filename.read_text())


def pending_records(root):
    return [(filename, record) for filename, record in committed_records(root)
            if record["video_status"] != "rendered" or not (filename.parent / record["video"]).exists()]


def render_pending(cfg, selection=None):
    """One camera, all recorded poses. No action replay or extra training."""
    import imageio.v2 as imageio
    from .train import initialize
    root = path(cfg["output"]) / "successes"
    if selection is None:
        if cfg.get('success_archive', {}).get('video') == 'representative_async_v1':
            raise ValueError('Async archive rendering requires an explicit video job')
        records = pending_records(root)
    else:
        from .video_archive import read, selected_records
        records = selected_records(cfg, read(selection))
    if not records:
        return
    render_cfg = copy.deepcopy(cfg)
    render_cfg["envs_per_task"] = 1
    render_cfg["render"]["enabled"] = True
    descriptors = json.loads(Path(records[0][1]["descriptors"]).read_text())
    runtime, _ = initialize(render_cfg, descriptors)
    try:
        for filename, record in records:
            data = torch.load(filename.parent / record["trajectory"], map_location="cpu", weights_only=False)
            group = runtime.groups[record["task_index"]]
            camera = group.scene["agentview_cam"]
            target = filename.parent / record["video"]
            temporary = target.with_name(target.stem + ".partial.mp4")
            maximum_error = 0.
            with imageio.get_writer(temporary, fps=round(1 / record["control_dt"]), macro_block_size=1) as video:
                for flat in data["physical_states"]:
                    flat, cursor, checks = flat.to(cfg["device"]), 0, []
                    for item in data["layout"]:
                        asset = group.scene[item["name"]]
                        state = flat[cursor:cursor+13].reshape(1, 13).clone(); cursor += 13
                        state[:, :3] += group.scene.env_origins
                        asset.write_root_state_to_sim(state)
                        checks.append((asset, state[:, :7].clone()))
                        joints = item["joints"]
                        if joints:
                            q = flat[cursor:cursor+joints].reshape(1, -1); cursor += joints
                            qvel = flat[cursor:cursor+joints].reshape(1, -1); cursor += joints
                            asset.write_joint_state_to_sim(q, qvel)
                    runtime.sim.render()
                    group.scene.update(group.step_dt)
                    for asset, pose in checks:
                        maximum_error = max(maximum_error, float((asset.data.root_state_w[:, :7] - pose).abs().max()))
                    camera.update(max(group.step_dt, camera.cfg.update_period), force_recompute=True)
                    video.append_data(camera.data.output["rgb"][0, ..., :3].cpu().numpy())
            if maximum_error > 1e-5:
                raise RuntimeError(f"Archived physical pose render mismatch: {maximum_error}")
            temporary.replace(target)
            record.update(video_status="rendered", video_frames=len(data["physical_states"]),
                max_root_pose_copy_error=maximum_error, render_method="recorded_physical_states_no_resimulation")
            atomic_json(filename, record)
    finally:
        runtime.close()


def write_catalog(output):
    root = Path(output) / "successes"
    sessions = [{**json.loads(f.read_text()), "directory": str(f.parent)}
                for f in sorted(root.glob("*/rank_*/*/status.json"))]
    atomic_json(root / "catalog.json", {"schema_version": "cadre.success_catalog.v1",
        "sessions": sessions, "counts": {mode: sum(s["archived_successes"] for s in sessions if s["mode"] == mode)
            for mode in ("training", "evaluation")}, "selection": "all native successes, no retention cap"})


def main():
    import argparse
    import sys
    from .config import load, ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--selection", help="Explicit, hash-checked success-video job")
    args = parser.parse_args()
    cfg = load(args.config)
    if not pending_records(path(cfg["output"]) / "successes"):
        return
    sys.path.insert(0, str(ROOT / "third_party/robotlearninglab/source/isaaclab_playground"))
    from isaaclab.app import AppLauncher
    launcher = AppLauncher({"headless": True, "device": cfg["device"], "enable_cameras": True,
                           "distributed": False, "multi_gpu": False, "fast_shutdown": True,
                           "kit_args": "--/validate/p2p/enabled=false --/validate/iommu/enabled=false"})
    try:
        render_pending(cfg, args.selection)
    except BaseException:
        import traceback
        atomic_json(path(cfg["output"]) / "successes/render_failure.json", {"traceback": traceback.format_exc()})
        traceback.print_exc(); sys.stderr.flush(); os._exit(1)
    finally:
        launcher.app.close()


if __name__ == "__main__":
    main()
