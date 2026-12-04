#!/usr/bin/env python3
"""Freeze an explicit initialization and supervise a fresh CADRE training run."""
from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def transport_executable(options):
    """The feedback CLI as the transport resolves it: a name on PATH, or a path."""
    configured = options["cli_path"]
    found = configured if os.sep in configured else shutil.which(configured)
    if not found or not Path(found).is_file():
        raise FileNotFoundError("Feedback CLI not found: " + configured)
    return Path(found).resolve()


def canonical_hash(path):
    value = json.loads(Path(path).read_text())
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def explicit_path(value):
    p = Path(value)
    p = p if p.is_absolute() else PROJECT / p
    for ancestor in (p, *p.parents):
        if ancestor.is_symlink():
            raise ValueError(f"Symlink is not an initialization/runtime input: {p}")
    return p.resolve()


def copy_regular(source, destination):
    source = explicit_path(source)
    if not source.is_file():
        raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    if sha(source) != sha(destination):
        raise ValueError(f"Copy hash mismatch: {source}")
    return {"source": str(source), "path": str(destination), "sha256": sha(destination)}


def copy_tree(source, destination):
    source = explicit_path(source)
    destination.mkdir(parents=True)
    for current, dirs, files in os.walk(source, followlinks=False):
        dirs[:] = [d for d in dirs if d not in {"__pycache__", ".pytest_cache"}]
        for name in [*dirs, *files]:
            if (Path(current) / name).is_symlink():
                raise ValueError(f"Source tree contains symlink: {Path(current) / name}")
        for name in files:
            if name.endswith((".pyc", ".pyo")):
                continue
            p = Path(current) / name
            copy_regular(p, destination / p.relative_to(source))


def freeze_stage_rules(options, rules_root, source=None):
    """Freeze reviewed stage owners beside the agent rules; never discover run memory."""
    source = Path(source or ROOT)
    manifest_file = source / 'skills/rule_distribution.json'
    if not manifest_file.exists():
        if '## Skill routing' in (Path(rules_root) / 'AGENT_RULES.md').read_text():
            raise ValueError('Stage-owned rules require their reviewed skill package')
        options.pop('stage_skills', None)
        return
    spec = importlib.util.spec_from_file_location('freeze_stage_policy',
        ROOT / 'runtime/source/cadre/framework/stage_skills.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    manifest = json.loads(manifest_file.read_text())
    if manifest != module.build_manifest(source):
        raise ValueError('Review stage policy index before freezing a method')
    runtime_source = Path(options.get('source_root', ROOT / 'runtime/source'))
    required = {'stage_skills.py': 'stage_owned_rules_v1', 'agent_feedback.py': 'model_rules',
                'temporal_evidence.py': 'record_skill', 'feedback.py': 'record_skill',
                'course_redesign.py': 'model_rules', 'multilevel_feedback.py': '_agent_stage',
                'config.py': 'stage_policy', 'branch_trials.py': 'stage_skills'}
    for filename, marker in required.items():
        target = runtime_source / 'cadre/framework' / filename
        if not target.is_file() or marker not in target.read_text():
            raise ValueError('Stage-owned policy requires the complete stage-aware runtime; '
                             'use a fresh run or a full method upgrade: '+filename)
    rules_root = Path(rules_root)
    if sha(rules_root / 'AGENT_RULES.md') != manifest['files']['AGENT_RULES.md']:
        raise ValueError('Selected agent rules and stage skill package differ')
    for relative in manifest['files']:
        if relative != 'AGENT_RULES.md':
            copy_regular(source / relative, rules_root / relative)
    target = rules_root / 'skills/rule_distribution.json'
    copy_regular(manifest_file, target)
    options['stage_skills'] = {'id': module.POLICY, 'manifest_path': str(target),
                              'manifest_sha256': sha(target)}


def environment(run, config_path=None):
    cfg = json.loads((config_path or run / "config.json").read_text())
    project = Path(cfg["agent_runtime"]["project_root"])
    upstream = Path(cfg["agent_runtime"]["upstream_source"])
    env = dict(os.environ)
    env.update(CADRE_ROOT=str(project), CADRE_RUN_ROOT=str(run.parent),
               PYTHONPATH=os.pathsep.join([cfg["agent_runtime"].get("source_root", str(run / "runtime/source")), str(upstream)]),
               NCCL_P2P_DISABLE="1", OMP_NUM_THREADS="4", PYTHONUNBUFFERED="1",
               PYTHONDONTWRITEBYTECODE="1", OMNI_KIT_ACCEPT_EULA="YES",
               ROBOTLEARNINGLAB_ENABLE_TELEOP="0")
    if cfg.get('agent_runtime', {}).get('multilevel', {}).get('execution') == 'parallel_matched_checkpoint_v1':
        # The selected method owns device validation. Import by its explicit
        # snapshot path so a workspace package cannot override it.
        source = Path(cfg['agent_runtime'].get('source_root', run/'runtime/source'))
        filename = source/'cadre/framework/parallel_trials.py'
        spec = importlib.util.spec_from_file_location('_agent_frozen_parallel_environment', filename)
        if spec is None or spec.loader is None:
            raise ValueError('Selected method has no parallel device policy')
        module = importlib.util.module_from_spec(spec)
        # Compiling the selected file directly avoids creating caches inside an
        # immutable snapshot when this launcher itself allows bytecode writes.
        exec(compile(filename.read_bytes(), str(filename), 'exec'), module.__dict__)
        resources = module.resolve_devices(cfg)
        env['CUDA_DEVICE_ORDER'] = resources['worker_cuda_device_order']
        env['CUDA_VISIBLE_DEVICES'] = resources['worker_cuda_visible_devices']
    if Path("/etc/vulkan/icd.d/nvidia_icd.json").is_file():
        env.setdefault("VK_ICD_FILENAMES", "/etc/vulkan/icd.d/nvidia_icd.json")
        env.setdefault("VK_DRIVER_FILES", env["VK_ICD_FILENAMES"])
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "LOCAL_WORLD_SIZE", "TORCHELASTIC_RUN_ID"):
        env.pop(key, None)
    return env


def freeze(config_path, provider_receipt, *, source=None):
    config_path = explicit_path(config_path)
    cfg = json.loads(config_path.read_text())
    provenance = config_path.with_suffix(".provenance.json")
    if not provenance.is_file():
        raise ValueError("A verified initialization provenance receipt is required")
    receipt = json.loads(provenance.read_text())
    initial = explicit_path(cfg["initial_descriptors"])
    expected = {row["sha256"] for row in receipt["initial_reward_identity_checks"]}
    if (expected != {sha(initial)} or canonical_hash(initial) != receipt["initial_reward_canonical_sha256"]):
        raise ValueError("R0 differs from the unified baseline initialization")
    if canonical_hash(explicit_path(cfg["curriculum"]["reference_descriptors"])) != receipt["initial_reward_canonical_sha256"]:
        raise ValueError("Initial fixed reference differs from the unified R0")
    # A test-only run (tools/final_test.py --config) makes no agent call and has no transport check.
    if provider_receipt is not None:
        provider = json.loads(explicit_path(provider_receipt).read_text())
        if (not provider.get("passed") or provider.get("requested_model") != cfg["feedback"]["model"]
                or provider.get("resolved_model") not in (None, cfg["feedback"]["model"])
                or provider.get("cli_sha256") != sha(transport_executable(cfg["feedback"]))):
            raise ValueError("The configured model needs a matching successful transport check")
    if any(cfg.get(k) for k in ("extends", "resume_from", "resume_checkpoint", "parent_run")):
        raise ValueError("This launcher starts only a fresh, fully resolved method")
    run = explicit_path(cfg["output"])
    if not run.is_relative_to(ROOT / "runs"):
        raise ValueError("Run output must be under " + str(ROOT / "runs"))
    if run.exists():
        raise FileExistsError(f"Use a new run ID: {run}")
    run.mkdir(parents=True)
    runtime = run / "runtime"
    runtime.mkdir()
    if provider_receipt is not None:
        copy_regular(provider_receipt, run / "provider_preflight.json")
    # An explicit source tree keeps unrelated working-tree changes out of a fork.
    source = explicit_path(source) if source else ROOT / "runtime/source"
    copy_tree(source, runtime / "source")
    upstream = runtime / "third_party/robotlearninglab/source/isaaclab_playground"
    copy_tree(PROJECT / "third_party/robotlearninglab/source/isaaclab_playground", upstream)
    if not cfg.get("isaaclab"):
        # The upstream registry discovers its own inventory from this layout.
        copy_tree(cfg["task_config_root"], runtime / "third_party/robotlearninglab/benchmarks/datasets/libero/config")
    active = copy.deepcopy(cfg)
    active["output"] = str(run)
    initialization = []
    for key, name in (("initial_descriptors", "initial_descriptors.json"), ("reward_config", "reward_config.json")):
        initialization.append(copy_regular(cfg[key], run / name))
        active[key] = str(run / name)
    for key, name in (("reference_descriptors", "curriculum_reference.json"),):
        initialization.append(copy_regular(cfg["curriculum"][key], run / name))
        active["curriculum"][key] = str(run / name)
    reset = cfg["curriculum"]["reset"]
    initialization.append(copy_regular(reset["bank"], run / "reset_bank.json"))
    active["curriculum"]["reset"]["bank"] = str(run / "reset_bank.json")
    copy_tree(cfg["task_config_root"], run / "initialization/task_configs")
    active["task_config_root"] = str(run / "initialization/task_configs")
    # Each task brings its own reviewed scene registry; copy the files its index names.
    source = explicit_path(cfg["descriptor_root"])
    for name in ["index.json", *sorted(set(json.loads((source / "index.json").read_text()).values()))]:
        initialization.append(copy_regular(source / name, run / "initialization/descriptors" / name))
    active["descriptor_root"] = str(run / "initialization/descriptors")
    if cfg.get("isaaclab"):
        # The frozen official environment contract: its digest binds the scene and state pools.
        initialization.append(copy_regular(cfg["isaaclab"]["environment_contract"], run / "environment_contract.json"))
        active["isaaclab"]["environment_contract"] = str(run / "environment_contract.json")
    if cfg.get("initial_states"):
        declared = active["initial_states"]
        # An official Isaac Lab task trains from its reset events and has no official state file.
        official = [("official", declared["official"])] if "official" in declared else []
        for name, entry in [*official, *declared["pools"].items()]:
            initialization.append(copy_regular(entry["path"], run / "initial_states" / f"{name}.json"))
            entry["path"] = str(run / "initial_states" / f"{name}.json")
    native = json.loads(explicit_path(cfg["success"]["contract"]).read_text())
    pins = {}
    for source, expected in native["source_sha256"].items():
        p = explicit_path(source)
        if sha(p) != expected:
            raise ValueError(f"Native source pin mismatch: {source}")
        if "/source/" in source:
            relative = source.split("/source/", 1)[1]
            target = runtime / "source" / relative
            if sha(target) != expected:
                raise ValueError(f"Native arithmetic changed: {relative}")
        else:
            relative = source.split("/native_sources/", 1)[-1] if "/native_sources/" in source else p.name
            target = run / "initialization/native_sources" / relative
            copy_regular(p, target)
        pins[str(target)] = expected
        for task in (native["tasks"].values() if isinstance(native["tasks"], dict) else ()):
            for site in task.get("sites", {}).values():
                if site.get("source_xml") == source:
                    site["source_xml"] = str(target)
    native["source_sha256"] = pins
    write(run / "native_success.json", native)
    active["success"]["contract"] = str(run / "native_success.json")
    for field in ("rules_path",):
        source = cfg["agent_runtime"][field]
        target = run / "rules" / explicit_path(source).relative_to(ROOT)
        initialization.append(copy_regular(source, target))
        active["agent_runtime"][field] = str(target)
    active['agent_runtime']['source_root'] = str(runtime / 'source')
    freeze_stage_rules(active['agent_runtime'], run / 'rules')
    renderer = runtime / "render_trace.py"
    copy_regular(cfg["agent_runtime"]["trace_renderer_path"], renderer)
    active["agent_runtime"]["trace_renderer_path"] = str(renderer)
    active["agent_runtime"].update(project_root=str(PROJECT), run_root=str(run), source_root=str(runtime / "source"),
                                     upstream_source=str(upstream),
                                     method_snapshot=str(run / "source_snapshot.json"))
    active["temporal_evidence"]["history_sources"] = []
    active["language"]["cache"] = str(run / "cache/task_embeddings.pt")
    active["language"]["model_cache"] = str(run / "cache/huggingface")
    write(run / "config.json", active)
    copy_regular(provenance, run / "initialization_provenance.json")
    write(run / "initialization_manifest.json", {
        "schema": "cadre.initialization_receipt.v1", "mode": "import", "inputs": initialization,
        "initial_reward_file_sha256": sha(run / "initial_descriptors.json"),
        "initial_reward_canonical_sha256": canonical_hash(run / "initial_descriptors.json"),
        "policy_initialization": "fresh",
        "seed": active["seed"], "checkpoint_inherited": False,
        "feedback_memory_inherited": False, "generation_invoked": False})
    copy_regular(Path(__file__), runtime / "launch_training.py")
    copy_regular(ROOT / "tools/render_run.py", runtime / "render_run.py")
    copy_regular(ROOT / "tools/experiment_store.py", runtime / "experiment_store.py")
    sources = {str(p.relative_to(run)): sha(p) for p in runtime.rglob("*") if p.is_file()}
    inputs = {str(p.relative_to(run)): sha(p) for p in run.rglob("*") if p.is_file() and not p.is_relative_to(runtime)}
    write(run / "source_snapshot.json", {"schema": "cadre.source_snapshot.v1", "source_sha256": sources,
        "initialization_sha256": inputs, "config_sha256": sha(run / "config.json"),
        "source_input": str(source), "symlinks": False})
    return run


def verify(run, snapshot_path=None):
    snapshot = json.loads((snapshot_path or run / "source_snapshot.json").read_text())
    for files in (snapshot["source_sha256"], snapshot["initialization_sha256"]):
        for name, expected in files.items():
            p = run / name
            if p.is_symlink() or sha(p) != expected:
                raise ValueError(f"Frozen method changed: {name}")


def render(run, revision=None):
    try:
        renderer = revision / "runtime/render_run.py" if revision else run / "runtime/render_run.py"
        subprocess.run([sys.executable, str(renderer), "--run", str(run)],
                       check=True, stdout=subprocess.DEVNULL, timeout=15)
        experiment = json.loads((run/'config.json').read_text()).get('agent_runtime', {}).get('experiment_root')
        if experiment:
            root = explicit_path(experiment)
            if not run.is_relative_to(root):
                raise ValueError('Experiment root does not contain this run')
            store = revision/'runtime/experiment_store.py' if revision and (revision/'runtime/experiment_store.py').is_file() else run/'runtime/experiment_store.py'
            subprocess.run([sys.executable, str(store), 'refresh', '--root', str(root)],
                           check=True, stdout=subprocess.DEVNULL, timeout=15)
    except (OSError, subprocess.SubprocessError) as exc:
        with (run / "dashboard_errors.log").open("a") as stream:
            stream.write(str(exc) + "\n")


def record_child_failure(run, phase, command, log_path, code):
    """Publish the current child's failure, never an inherited status traceback."""
    state = json.loads((run/'status.json').read_text()) if (run/'status.json').exists() else {}
    with log_path.open('rb') as stream:
        stream.seek(max(0, log_path.stat().st_size-16000))
        tail = stream.read().decode('utf-8', errors='replace')
    receipt = {'schema': 'cadre.child_failure.v1', 'timestamp': time.time(),
        'phase': phase, 'command': command, 'exit_code': code,
        'log': {'path': str(log_path), 'sha256': sha(log_path)}, 'traceback': tail,
        'error': f'{phase} exited with code {code}',
        'pending_comparison': state.get('pending_comparison'),
        'feedback_directory': state.get('active_feedback_dir')}
    path = run/'failures'/f'child_{time.time_ns()}.json'
    write(path, receipt)
    write(run/'status.json', {**state, 'status': 'failed', 'exit_code': code,
        'error': receipt, 'active_failure': str(path)})
    return path


def gpu_guard_module(run):
    spec = importlib.util.spec_from_file_location('cadre_gpu_guard', run/'runtime/source/cadre/framework/gpu_guard.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def resume_after_transient_failure(run, cfg, log_path, revision):
    """A learner that died of a GPU allocation or simulator failure resumes from its latest checkpoint.

    At most MAX_RETRIES resumes per checkpoint update, each after a wait and once its card has room;
    other failures, and runs under a method revision, keep the failure for inspection.
    """
    guard = gpu_guard_module(run)
    launch = json.loads((run/'launch.json').read_text()) if (run/'launch.json').is_file() else {}
    if revision or not (run/'latest.pt').is_file() or not guard.is_transient(
            guard.failure_text(run, log_path, launch.get('started_at', 0.))):
        return False
    state = json.loads((run/'status.json').read_text()) if (run/'status.json').is_file() else {}
    update = state.get('last_logged_update')
    ledger_file = run/'transient_resumes.json'
    ledger = json.loads(ledger_file.read_text()) if ledger_file.is_file() else []
    if sum(r['update'] == update for r in ledger) >= guard.MAX_RETRIES:
        return False
    ledger.append({'update': update, 'time': time.time(), 'log': str(log_path)})
    write(ledger_file, ledger)
    write(run/'status.json', {**state, 'status': 'resuming_after_transient_failure', 'transient_resumes': len(ledger)})
    time.sleep(guard.RETRY_WAIT_SECONDS)
    device = str(cfg.get('device', 'cuda:0'))
    if device.startswith('cuda:'):
        guard.wait_for_room(int(device.split(':')[1]), lambda: check_user_stop(run))
    check_user_stop(run)
    return True


def supervise(run, python, resume=None, revision=None, comparison_only=False):
    """Publish supervisor exceptions even when no diagnosis has ever run."""
    try:
        return _supervise(run, python, resume, revision, comparison_only)
    except Exception as error:
        import traceback
        if not (run/'STOP').exists() and not (run/'repair_service/STOP').exists():
            try:
                current = json.loads((run/'status.json').read_text()) if (run/'status.json').exists() else {}
                if current.get('status') != 'stopped_by_user':
                    receipt = {'schema': 'cadre.supervisor_failure.v1', 'timestamp': time.time(),
                        'error': str(error), 'traceback': traceback.format_exc()}
                    write(run/'supervisor_failure.json', receipt)
                    write(run/'status.json', {**current, 'status': 'failed', 'error': receipt})
            except OSError:
                pass  # The independent watchdog also detects an exited owner.
        raise


def _supervise(run, python, resume=None, revision=None, comparison_only=False):
    check_user_stop(run)
    verify(run)
    if revision:
        revision = explicit_path(revision)
        if not revision.is_relative_to(run / "method_revisions"):
            raise ValueError("Method revision must be explicitly versioned in this run")
        verify(run, revision / "source_snapshot.json")
    config_path = revision / "config.json" if revision else run / "config.json"
    preflight_path = revision / "startup_preflight.json" if revision else run / "startup_preflight.json"
    preflight = json.loads(preflight_path.read_text())
    if not preflight.get("ready_for_runtime_check") or preflight.get("config_sha256") != sha(config_path):
        raise ValueError("A successful preflight receipt for this configuration is required")
    cfg = json.loads(config_path.read_text())
    source = Path(cfg["agent_runtime"].get("source_root", run / "runtime/source"))
    lock = (run / "supervisor.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    # An interrupted supervisor can leave its learner alive; never start twice.
    previous = json.loads((run / "launch.json").read_text()) if (run / "launch.json").is_file() else {}
    old_status = json.loads((run / "status.json").read_text()) if (run / "status.json").is_file() else {}
    for pid in {previous.get("training_pid"), previous.get("coordinator_pid"),
                old_status.get("training_pid"), old_status.get("comparison_coordinator_pid")} - {None}:
        try:
            arguments = (Path("/proc") / str(pid) / "cmdline").read_bytes().split(b"\0")
        except FileNotFoundError:
            continue
        if str(run / "config.json").encode() in arguments or str(config_path).encode() in arguments:
            raise RuntimeError(f"A training process for this run is still alive: {pid}")
    command = training_command(cfg, python, config_path)
    if resume:
        checkpoint = Path(resume).resolve()
        if not checkpoint.is_relative_to(run):
            raise ValueError("Resume must use an explicit checkpoint from this run")
        if revision:
            recovery = json.loads((revision / "recovery_receipt.json").read_text())
            validate_revision_resume(run, revision, checkpoint, recovery)
        command.extend(["--resume", str(checkpoint)])
    log_name = "launcher.log" if not resume and not revision else f"launcher_resume_{time.time_ns()}.log"
    child_env = environment(run, config_path)
    child_env['CADRE_LOCK_FD'] = str(lock.fileno())
    check_user_stop(run)
    child = None
    child_phase, child_command, child_log = 'training', command, run/log_name
    if not comparison_only:
        with (run / log_name).open("x") as log:
            child = subprocess.Popen(command, cwd=source, env=child_env,
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True, pass_fds=(lock.fileno(),))
        write(run / "launch.json", {"supervisor_pid": os.getpid(), "training_pid": child.pid,
            "command": command, "source_runtime": str(source), "backend": cfg.get("simulation_backend", "isaac_physx"),
            "log_path": str(child_log), "started_at": time.time(),
            "method_revision": str(revision) if revision else None})
    if revision:
        write(run / "active_method.json", {"revision": revision.name, "configuration": str(config_path),
            "source_snapshot": str(revision / "source_snapshot.json"), "source_root": str(source),
            "method_manifest": cfg["agent_runtime"]["method_manifest_path"], "recovery": str(revision / "recovery_receipt.json")})
    stopped = False
    def stop(signum, frame):
        nonlocal stopped
        stopped = True
        try:
            if child is not None:
                os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    while child is not None and child.poll() is None:
        try:
            check_user_stop(run)
        except RuntimeError:
            stop(signal.SIGTERM, None)
        render(run, revision)
        try:
            child.wait(timeout=20)
        except subprocess.TimeoutExpired:
            pass
    code = child.returncode if child is not None else 0
    state_file = run / 'status.json'
    if code and not stopped and resume_after_transient_failure(run, cfg, child_log, revision):
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
        return supervise(run, python, resume=run/'latest.pt', revision=revision)
    state = json.loads(state_file.read_text()) if state_file.exists() else {}
    if not stopped and code == 0 and state.get('status') == 'comparison_pending':
        check_user_stop(run)
        comparison = Path(state['pending_comparison']).parent
        child_phase, child_log = 'comparison', comparison/'coordinator.log'
        with (comparison / 'coordinator.log').open('a') as log:
            coordinator_command = [python, '-m', 'cadre.framework.branch_trials', '--run', str(run), '--config', str(config_path)]
            child_command = coordinator_command
            process = subprocess.Popen(coordinator_command,
                cwd=source, env=child_env, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True, pass_fds=(lock.fileno(),))
            child = process
            write(run / 'launch.json', {'supervisor_pid': os.getpid(), 'training_pid': None,
                'coordinator_pid': process.pid, 'command': coordinator_command,
                'log_path': str(child_log), 'started_at': time.time(),
                'source_runtime': str(source), 'backend': cfg.get('simulation_backend', 'isaac_physx'),
                'method_revision': str(revision) if revision else None})
            current = json.loads(state_file.read_text())
            write(state_file, {**current, 'comparison_coordinator_pid': process.pid})
            while process.poll() is None:
                try:
                    check_user_stop(run)
                except RuntimeError:
                    stop(signal.SIGTERM, None)
                render(run, revision)
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    pass
        code = process.returncode
        if code == 0 and not stopped:
            check_user_stop(run)
            final_state = json.loads(state_file.read_text())
            if final_state.get('status') == 'completed_early_stop':
                # The comparison ended the run; its best evaluated checkpoint is the result.
                render(run, revision)
                return code
            comparison = Path(final_state.get('completed_comparison', comparison))
            if comparison.parent != run/'comparisons':
                raise ValueError('Completed comparison leaves the current run')
            commit = json.loads((comparison / 'commit.json').read_text())
            checkpoint = Path(commit['checkpoint']['path'])
            if not checkpoint.is_relative_to(run) or sha(checkpoint) != commit['checkpoint']['sha256']:
                raise ValueError('Comparison continuation changed before supervisor resume')
            fcntl.flock(lock, fcntl.LOCK_UN)
            lock.close()
            next_revision = Path(commit['method_revision']) if commit.get('method_revision') else revision
            if commit.get('configuration') and (next_revision is None or commit['configuration'] != {
                    'path': str(next_revision/'config.json'), 'sha256': sha(next_revision/'config.json')}):
                raise ValueError('Curriculum continuation configuration changed')
            return supervise(run, python, resume=checkpoint, revision=next_revision)
    try:
        check_user_stop(run)
    except RuntimeError:
        stopped = True
    if stopped or code:
        if code and not stopped and terminal_status(
                json.loads(state_file.read_text()).get('status') if state_file.exists() else None, code, stopped) == 'failed':
            record_child_failure(run, child_phase, child_command, child_log, code)
        p = run / "status.json"
        state = json.loads(p.read_text()) if p.is_file() else {}
        write(p, {**state, "status": terminal_status(state.get("status"), code, stopped), "exit_code": code})
    render(run, revision)
    return code


def check_user_stop(run):
    """A completed subprocess never overrides an explicit run stop."""
    run = Path(run)
    filename = run/'status.json'
    status = json.loads(filename.read_text()) if filename.is_file() else {}
    if (run/'STOP').exists() or status.get('status') == 'stopped_by_user':
        if status.get('status') != 'stopped_by_user':
            write(filename, {**status, 'status': 'stopped_by_user', 'stop_source': 'run/STOP'})
        raise RuntimeError('Training remains stopped by user')


def training_command(cfg, python, config_path):
    # The main learner and every trial branch are single-rank processes on their own GPU.
    if cfg['expected_world_size'] != 1:
        raise ValueError('Parallel matched-checkpoint training requires its explicit single-rank topology')
    return [python, '-m', 'cadre.framework.train', '--config', str(config_path), '--mode', 'train']


def terminal_status(current, exit_code, stopped):
    """Keep the learner's durable failure route visible to the watchdog."""
    if stopped or current == "stopped_by_user":
        return "stopped_by_user"
    if exit_code and current not in {"repair_pending", "needs_action", "needs_attention",
                                     "reward_retry_budget_exhausted", "reward_regeneration_needs_action",
                                     "curriculum_revision_needs_action", "curriculum_trial_budget_exhausted",
                                     "course_reward_budget_exhausted"}:
        return "failed"
    return current


def validate_revision_resume(run, revision, checkpoint, recovery):
    if checkpoint == Path(recovery['checkpoint']['path']):
        if sha(checkpoint) != recovery['checkpoint']['sha256']:
            raise ValueError('Recovery checkpoint differs from the frozen receipt')
        return
    if (checkpoint.name != 'continuation.pt' or checkpoint.parent.parent != run/'comparisons'):
        raise ValueError('Revision resume requires its recovery checkpoint or committed comparison')
    commit = json.loads((checkpoint.parent/'commit.json').read_text())
    request = json.loads((checkpoint.parent/'request.json').read_text())
    if (commit['checkpoint'] != {'path': str(checkpoint), 'sha256': sha(checkpoint)}
            or request['config'] != {'path': str(revision/'config.json'), 'sha256': sha(revision/'config.json')}):
        raise ValueError('Comparison continuation belongs to another revision or changed')


def start_repair_watchdog(run, python):
    tool = ROOT/'tools/auto_repair.py'
    if not tool.exists():
        raise FileNotFoundError('Automatic repair requires the workspace launcher')
    subprocess.run([python, str(tool), '--run', str(run)], check=True, timeout=120)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--provider-check", type=Path)
    parser.add_argument("--supervise", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--method-revision", type=Path)
    parser.add_argument("--comparison-only", action="store_true")
    parser.add_argument("--fresh-recovery", action="store_true")
    parser.add_argument("--auto-repair", action="store_true",
                        help="also start the repair watchdog, which asks the agent to patch the run's source after a failure")
    args = parser.parse_args()
    if args.fresh_recovery:
        if not args.supervise or not args.method_revision or args.resume:
            parser.error('Fresh recovery requires a frozen revision and no resume checkpoint')
        receipt = json.loads((args.method_revision/'recovery_receipt.json').read_text())
        if (receipt.get('checkpoint') is not None
                or receipt.get('incident', {}).get('resume_mode') != 'fresh'
                or (args.supervise/'latest.pt').exists()):
            parser.error('Fresh recovery cannot discard existing learning state')
    if args.method_revision and not args.resume and not args.fresh_recovery:
        parser.error("A method revision requires an explicit current-run checkpoint")
    if args.comparison_only and not (args.supervise and args.method_revision and args.resume):
        parser.error("--comparison-only requires an explicit run, method revision and evidence checkpoint")
    if args.supervise:
        raise SystemExit(supervise(args.supervise.resolve(), args.python, args.resume, args.method_revision, args.comparison_only))
    if args.method_revision:
        parser.error("--method-revision requires --supervise and an explicit checkpoint")
    if args.config is None:
        parser.error("--config is required for a fresh launch")
    if args.resume:
        parser.error("Resume uses --supervise with an explicit run-local checkpoint")
    if args.provider_check is None:
        parser.error("--provider-check requires an explicit successful model transport receipt")
    run = freeze(args.config, args.provider_check)
    try:
        env = environment(run)
        with (run / "preflight.log").open("x") as log:
            result = subprocess.run([args.python, "-m", "cadre.framework.train", "--config", str(run / "config.json"),
                "--mode", "preflight"], cwd=run / "runtime/source", env=env, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"Preflight failed; inspect {run / 'preflight.log'}")
        preflight = json.loads((run / "preflight.log").read_text())
        write(run / "startup_preflight.json", {**preflight, "config_sha256": sha(run / "config.json")})
        if not preflight.get("ready_for_runtime_check"):
            raise RuntimeError(f"Preflight reports missing dependencies: {run / 'startup_preflight.json'}")
    except Exception as error:
        import traceback
        write(run/'supervisor_failure.json', {'phase': 'preflight', 'error': str(error), 'traceback': traceback.format_exc()})
        write(run/'status.json', {'status': 'failed', 'last_logged_update': 0, 'error': str(error)})
        if not args.prepare_only and args.auto_repair:
            start_repair_watchdog(run, args.python)
        raise
    render(run)
    if args.prepare_only:
        print(json.dumps({"run": str(run), "prepared": True, "training_started": False}))
        return
    command = [sys.executable, str(run / "runtime/launch_training.py"), "--supervise", str(run), "--python", args.python]
    with (run / "supervisor.log").open("x") as log:
        child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                 cwd=run, start_new_session=True)
    if args.auto_repair:
        start_repair_watchdog(run, args.python)
    print(json.dumps({"run": str(run), "supervisor_pid": child.pid, "training_started": True}))


if __name__ == "__main__":
    main()
