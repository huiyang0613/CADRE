#!/usr/bin/env python3
"""Group one experiment's runs and preserve source-linked history without moving it."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import html
import json
import os
from pathlib import Path
import shutil
import stat

ROOT = Path(__file__).resolve().parents[1]


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path, default=None):
    if not Path(path).exists():
        return {} if default is None else default
    if Path(path).is_symlink():
        raise ValueError("Experiment records cannot follow symlinks")
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def contained(root, relative):
    path = root / relative
    if not path.resolve().is_relative_to(root.resolve()) or path.is_symlink():
        raise ValueError("Experiment member must remain inside its root")
    return path


def prepare(base_config, root):
    """Create a fresh experiment; copy only static configuration, never run state."""
    root, base_config = Path(root).absolute(), Path(base_config).resolve()
    if root.exists() or root.resolve() != root:
        raise FileExistsError("Use a new experiment directory without symlinks")
    cfg = read(base_config)
    receipt = read(base_config.with_suffix(".provenance.json"))
    if sha(base_config) != receipt["config_sha256"]:
        raise ValueError("Base configuration differs from its provenance")
    if receipt["initialization"] != {**receipt["initialization"], "policy": "fresh", "update": 0,
                                      "checkpoint": None, "memory_imported": False}:
        raise ValueError("Experiment launch requires fresh initialization")
    cfg["output"] = str(root / "attempts/attempt_0001")
    cfg["agent_runtime"]["experiment_root"] = str(root)
    cfg["agent_runtime"]["experiment_id"] = root.name
    if cfg['agent_runtime'].get('multilevel', {}).get('enabled') and cfg.get('feedback', {}).get('trigger') == 'curriculum_stall':
        cfg['agent_runtime'].setdefault('course_entry_recovery', {
            'policy_id': 'course_entry_retry_v1', 'stall_evaluations': 5, 'max_retries_per_context': None})
        cfg['agent_runtime'].setdefault('failed_trial_retry', {
            'policy_id': 'failed_trials_regenerate_v1', 'max_rounds': None})
    cfg["temporal_evidence"]["history_sources"] = []
    launch = root / "configuration/launch.json"
    write(launch, cfg)
    receipt.update(config_sha256=sha(launch), run_id=root.name + "/attempts/attempt_0001",
        experiment_parent_configuration={"path": str(base_config), "sha256": sha(base_config)},
        method_note="Fresh experiment namespace. Historical experiment artifacts and memory are not inputs.")
    write(launch.with_suffix(".provenance.json"), receipt)
    write(root/"experiment.json", {"schema": "cadre.experiment_store.v1", "experiment_id": root.name,
        "created_at": now(), "kind": "fresh", "initial_reward_sha256": receipt["initial_reward_canonical_sha256"],
        "configuration": "configuration/launch.json", "memory_imported": False,
        "members": [{"id": "attempt_0001", "path": "attempts/attempt_0001", "role": "fresh_training"}],
        "update_identity": "(member_id, branch_id, update); update alone is not a global clock"})
    refresh(root)
    return launch


def archive(root, sources):
    """Copy all regular files byte-for-byte. Preserve link metadata without following it."""
    root = Path(root).absolute()
    if root.exists() or root.resolve() != root:
        raise FileExistsError("Archive destination must be new and have no symlink ancestors")
    sources = [Path(p).absolute() for p in sources]
    if len({p.name for p in sources}) != len(sources):
        raise ValueError("Duplicate archive member IDs")
    for source in sources:
        if source.resolve() != source or not source.is_dir() or root.is_relative_to(source):
            raise ValueError("Archive sources must be explicit separate directories")
    root.mkdir(parents=True)
    manifest, members, links = [], [], []
    for source in sources:
        target = root/"history"/source.name
        target.mkdir(parents=True)
        for directory, dirs, files in os.walk(source, followlinks=False):
            for name in list(dirs):
                p = Path(directory)/name
                if p.is_symlink():
                    links.append({"member": source.name, "path": str(p.relative_to(source)), "target": os.readlink(p)})
                    dirs.remove(name)
            for name in files:
                p = Path(directory)/name
                rel = p.relative_to(source)
                if p.is_symlink():
                    links.append({"member": source.name, "path": str(rel), "target": os.readlink(p)})
                    continue
                if not stat.S_ISREG(p.stat().st_mode):
                    raise ValueError("Archive contains a non-regular artifact: " + str(p))
                dest = target/rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                before = sha(p)
                shutil.copy2(p, dest)
                if before != sha(dest) or before != sha(p):
                    raise ValueError("Source changed during archive: " + str(p))
                manifest.append({"source": str(p), "path": str(dest.relative_to(root)),
                                 "sha256": before, "bytes": dest.stat().st_size})
        members.append({"id": source.name, "path": str(target.relative_to(root)),
                        "role": "historical_snapshot", "source": str(source)})
    write(root/"archive_manifest.json", {"schema": "cadre.archive_manifest.v1", "created_at": now(),
        "files": manifest, "file_count": len(manifest), "bytes": sum(r["bytes"] for r in manifest),
        "symlink_metadata": links, "sources_moved": False, "content_rewritten": False,
        "restore_note": "Embedded absolute paths refer to original frozen locations. Use the path map for browsing; do not execute archived configurations."})
    write(root/"experiment.json", {"schema": "cadre.experiment_store.v1", "experiment_id": root.name,
        "created_at": now(), "kind": "historical_archive", "members": members,
        "eligible_for_new_run_memory": False,
        "update_identity": "(member_id, branch_id, update); diagnoses and retraining origins differ"})
    refresh(root)


def collect_member(root, member):
    run = contained(root, member["path"])
    state = read(run/"status.json")
    events = []
    def add(kind, file, **details):
        events.append({"member": member["id"], "kind": kind,
                       "path": str(file.relative_to(root)), **details})
    if (run/"initialization_manifest.json").exists():
        r = read(run/"initialization_manifest.json")
        add("initialization", run/"initialization_manifest.json", policy=r.get("policy_initialization"),
            reward_hash=r.get("initial_reward_canonical_sha256"))
    for file in sorted((run/"curriculum").glob("update_*.json")):
        r=read(file)
        if r.get("action") in ("promote", "increase_distance", "mastered"):
            add("promotion", file, update=r.get("update"), action=r["action"],
                next_course=r.get("next_course"), state_course=(r.get("state") or {}).get("course_index"))
    # Include comparisons and nested method attempts, but never treat an admitted proposal as an activation.
    feedback_folders = sorted((run/"feedback").glob("update_*"))
    feedback_folders += sorted((run/"feedback").glob("update_*/reward_retries/round_*"))
    for folder in sorted(feedback_folders):
        for file in [folder/"report.json", *sorted((folder/"method_attempts").glob("*/report.json"))]:
            if not file.exists(): continue
            r=read(file)
            add("diagnosis", file, update=r.get("update"), status=r.get("status"),
                canonical=file.parent==folder, admitted_levels=[c["level"] for c in (r.get("admitted_candidates") or [])])
        for name in ("activation.json", "failure_route.json", "deferred.json"):
            file=folder/name
            if file.exists():
                r=read(file);add("activation" if name.startswith("activation") else "feedback_failure", file,
                    update=r.get("update"), status=r.get("status", r.get("recovery")), reward_hash=r.get("active_descriptor_hash"))
    for file in sorted((run/"comparisons").glob("update_*/result.json")):
        r=read(file);add("course_recovery" if r.get('schema') == 'cadre.course_entry_recovery.v1' else "selection", file, update=r.get("update"), selected_level=r.get("selected_level"),
                        selection_update=r.get("selection_update"), reason=r.get("reason"))
        commit=file.parent/'commit.json'
        if commit.exists():
            c=read(commit)
            add('continuation_commit',commit,update=c.get('update'),selected_level=r.get('selected_level'))
            if (state.get('last_logged_update') or 0) > (c.get('update') or 0):
                add('training_after_selection',run/'status.json',update=state['last_logged_update'],
                    selection_update=c.get('update'),selected_level=r.get('selected_level'))
    for file in sorted((run/"repairs").glob("*/result.json")):
        r=read(file);add("repair", file, status=r.get("status"), training_resumed=r.get("training_resumed"))
    return {**member, "status": state.get("status", "prepared"), "last_update": state.get("last_logged_update"),
            "course": (state.get("curriculum") or {}).get("course"), "events": events}


def refresh(root):
    root=Path(root).absolute()
    manifest=read(root/"experiment.json")
    if manifest.get("schema") != "cadre.experiment_store.v1":
        raise ValueError("An explicit experiment manifest is required")
    members=[collect_member(root,m) for m in manifest["members"]]
    events=[e for m in members for e in m.pop("events")]
    write(root/"timeline.json", {"generated_at": now(), "members": members, "events": events,
        "ordering": "Grouped by source member; checkpoint updates are not comparable across forks."})
    capabilities = {"initialization": "not_observed", "diagnosis": "not_observed", "candidate_admission": "not_observed",
        "parallel_trials_and_selection": "not_observed", "activation": "not_observed",
        "training_after_selection": "not_observed", "automatic_repair": "not_observed"}
    for e in events:
        if e["kind"]=="initialization": capabilities["initialization"]="observed"
        if e["kind"]=="diagnosis":
            capabilities["diagnosis"]="observed"
            if e["admitted_levels"]: capabilities["candidate_admission"]="observed"
        if e["kind"]=="selection": capabilities["parallel_trials_and_selection"]="observed"
        if e["kind"]=="activation" and e["status"]=="applied": capabilities["activation"]="observed"
        if e['kind']=='continuation_commit' and e.get('selected_level') is not None: capabilities['activation']='observed'
        if e['kind']=='training_after_selection': capabilities['training_after_selection']='observed'
        if e["kind"]=="repair": capabilities["automatic_repair"]="observed_success" if e.get("training_resumed") else "attempted_not_resumed"
    write(root/"capabilities.json", {"generated_at": now(), "observed": capabilities,
        "limits": ["Observed files do not establish learning benefit.",
            "Course-entry retries are opt-in by frozen method; automatic regression protection and curriculum/PPO editing still require integration.",
            "A complete autonomous loop requires selection followed by verified continuation, not only candidate admission."]})
    esc=lambda x:html.escape(str(x))
    parts=['<!doctype html><html lang="en"><meta charset="utf-8"><title>Experiment</title>',
        '<meta http-equiv="refresh" content="30"><style>body{font:15px system-ui;max-width:1200px;margin:36px auto;padding:0 20px;color:#243445}table{border-collapse:collapse;width:100%}td,th{padding:10px;border-bottom:1px solid #ddd;text-align:left;overflow-wrap:anywhere}a{color:#1766a5}small{color:#65758b}</style>',
        '<h1>'+esc(manifest["experiment_id"])+'</h1>',
        '<p><a href="timeline.json">Timeline JSON</a> · <a href="capabilities.json">Automation status</a> · <a href="experiment.json">Manifest</a></p>',
        '<p>Updates identify checkpoints within a run or branch. Fork origins and diagnosis evidence are recorded separately.</p>',
        ]
    milestones=read(root/'milestones.json', [])
    if milestones:
        parts.append('<h2>Experimental lineage</h2><table><tr><th>Checkpoint</th><th>Meaning</th><th>Record</th></tr>')
        for row in milestones:
            source=contained(root,row['path'])
            if not source.is_file(): raise ValueError('Missing milestone source')
            parts.append('<tr><td>'+esc(row['checkpoint'])+'</td><td>'+esc(row['meaning'])+'</td><td><a href="'+esc(row['path'])+'">Evidence</a></td></tr>')
        parts.append('</table>')
    parts.append('<h2>Runs</h2><table><tr><th>Member</th><th>Status</th><th>Update</th><th>Course</th></tr>')
    for m in members:
        href=m['path']+'/index.html' if (root/m['path']/'index.html').exists() else m['path']+'/status.json'
        parts.append('<tr><td><a href="'+esc(href)+'">'+esc(m['id'])+'</a></td><td>'+esc(m['status'])+'</td><td>'+esc(m['last_update'])+'</td><td>'+esc(m['course'])+'</td></tr>')
    parts.append('</table><h2>Recorded transitions</h2><table><tr><th>Member / update</th><th>Event</th><th>Result</th></tr>')
    for e in events:
        summary={k:v for k,v in e.items() if k not in ('member','kind','path','update')}
        parts.append('<tr><td>'+esc(e['member'])+' / '+esc(e.get('update',''))+'</td><td><a href="'+esc(e['path'])+'">'+esc(e['kind'])+'</a></td><td>'+esc(json.dumps(summary,ensure_ascii=False))+'</td></tr>')
    parts.append('</table><p><small>Updated '+esc(now())+'</small></p></html>')
    tmp=root/'index.html.tmp';tmp.write_text(''.join(parts));tmp.replace(root/'index.html')
    return members


def main():
    parser=argparse.ArgumentParser(__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    p=sub.add_parser("prepare");p.add_argument("--base-config",type=Path,required=True);p.add_argument("--root",type=Path,required=True)
    p=sub.add_parser("archive");p.add_argument("--root",type=Path,required=True);p.add_argument("--source",type=Path,action="append",required=True)
    p=sub.add_parser("refresh");p.add_argument("--root",type=Path,required=True)
    args=parser.parse_args()
    if args.command=="prepare": print(prepare(args.base_config,args.root))
    elif args.command=="archive": archive(args.root,args.source)
    else: refresh(args.root)


if __name__=="__main__": main()
