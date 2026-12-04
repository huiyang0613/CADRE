"""Stage-owned policy loading. Pure file operations; no model or simulator calls."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

POLICY = "stage_owned_rules_v1"
STAGES = ("memory-retrieve", "rl-diagnose", "reward-revise", "course-reward-redesign",
          "trial-review", "memory-maintain", "runtime-repair")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def rule_rows(text):
    rows = {}
    for match in re.finditer(r"^\| ([HCFMEV]\d+) \|[^\n]*$|^\*\*(V\d+) [^\n]*$", text, re.M):
        key = match[1] or match[2]
        if key in rows:
            raise ValueError("Duplicate rule: " + key)
        rows[key] = match[0]
    return rows


def regular(root, relative):
    candidate = root / relative
    if Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise ValueError("Policy file must stay within the frozen rules root")
    if any(p.is_symlink() for p in (candidate, *candidate.parents)):
        raise ValueError("Policy files cannot use symlinks")
    if not candidate.is_file():
        raise ValueError("Missing policy file: " + str(candidate))
    return candidate


def build_manifest(root):
    """Index one authoritative owner per rule; never copy rule text."""
    root = Path(root)
    global_text = regular(root, "AGENT_RULES.md").read_text()
    version = re.search(r"^\| Rules version \| `([^`]+)` \|$", global_text, re.M)
    if not version:
        raise ValueError("Missing rules version")
    actual = {p.parent.name for p in (root / "skills").glob("*/SKILL.md")}
    if actual != set(STAGES):
        raise ValueError("Review stage allocation before adding/removing a skill")
    files, owners, stages = {}, {}, {}

    def add(relative):
        data = regular(root, relative).read_bytes()
        files[relative] = sha(data)
        for key, row in rule_rows(data.decode()).items():
            if key in owners:
                raise ValueError("Multiple owners for rule: " + key)
            owners[key] = {"path": relative, "sha256": sha(row.encode())}
        return data.decode()

    add("AGENT_RULES.md")
    for stage in STAGES:
        entry, rules = f"skills/{stage}/SKILL.md", f"skills/{stage}/references/rules.md"
        text = add(entry)
        for link in ("../../AGENT_RULES.md", "references/rules.md"):
            if f"]({link})" not in text:
                raise ValueError(f"{entry} is missing required reference {link}")
        add(rules)
        stages[stage] = {"entry": entry, "references": [rules],
                         "execution": "integrated"}
    return {"schema": POLICY, "rules_version": version[1], "top_level": "AGENT_RULES.md",
            "files": files, "rule_owners": owners, "stages": stages}


def options(cfg):
    value = cfg.get("agent_runtime", {}).get("stage_skills")
    if value is not None and value.get("id") != POLICY:
        raise ValueError("Unknown stage skill policy")
    return value


def catalog(cfg):
    opt = options(cfg)
    if opt is None:
        return None
    filename = Path(opt["manifest_path"])
    root = filename.parent.parent
    regular(root, "skills/rule_distribution.json")
    if filename != root / "skills/rule_distribution.json":
        raise ValueError("Invalid frozen skill manifest path")
    data = filename.read_bytes()
    if sha(data) != opt["manifest_sha256"]:
        raise ValueError("Frozen stage skill manifest changed")
    manifest = json.loads(data)
    if manifest.get("schema") != POLICY or set(manifest.get("stages", {})) != set(STAGES):
        raise ValueError("Invalid stage skill manifest")
    if Path(cfg["agent_runtime"]["rules_path"]) != root / manifest["top_level"]:
        raise ValueError("Skill package and top-level policy use different method roots")
    return root, manifest


def read_stage(cfg, stage):
    """Read global policy and the selected skill; never follow prose links."""
    info = catalog(cfg)
    if info is None:
        return None
    if stage not in STAGES:
        raise ValueError("Unknown execution stage: " + str(stage))
    root, manifest = info
    item = manifest["stages"][stage]
    names = [manifest["top_level"], item["entry"], *item["references"]]
    documents = []
    for name in names:
        filename = regular(root, name)
        data = filename.read_bytes()
        if sha(data) != manifest["files"][name]:
            raise ValueError("Frozen stage policy changed: " + name)
        documents.append({"path": str(filename), "sha256": sha(data), "text": data.decode()})
    return {"stage": stage, "policy": POLICY, "rules_version": manifest["rules_version"],
            "manifest_sha256": options(cfg)["manifest_sha256"], "documents": documents}


def receipt(bundle, execution):
    return {k: v for k, v in bundle.items() if k != "documents"} | {
        "execution": execution, "documents": [{k: d[k] for k in ("path", "sha256")}
                                               for d in bundle["documents"]],
        "claim": "Loaded policy files; not proof of model compliance or new executor capabilities."}


def record(cfg, folder, stage, *, execution="deterministic_tool"):
    bundle = read_stage(cfg, stage)
    if bundle is None:
        return None
    folder = Path(folder) / "skill_loads"
    folder.mkdir(parents=True, exist_ok=True)
    value = receipt(bundle, execution)
    filename = folder / (stage + ".json")
    if filename.exists() and json.loads(filename.read_text()) != value:
        raise ValueError("Stage load changed inside a frozen attempt")
    filename.write_text(json.dumps(value, indent=2) + "\n")
    return bundle


def model_rules(cfg, stage):
    bundle = read_stage(cfg, stage)
    if bundle is None:
        return None
    return {"top_level": bundle["documents"][0], "stage_skill": bundle["documents"][1],
            "stage_rules": bundle["documents"][2]}
