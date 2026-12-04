#!/usr/bin/env python3
"""Render one explicitly selected run as an offline experiment dashboard."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import html
import json
from pathlib import Path
import os


def read(path, default=None):
    try:
        if path.is_symlink():
            raise ValueError("Report input cannot be a symlink")
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {} if default is None else default


def esc(value):
    return html.escape(str(value))


def link(run, path, label):
    path = Path(path)
    if path.is_file() and path.resolve().is_relative_to(run):
        return f'<a href="{esc(path.relative_to(run).as_posix())}">{esc(label)}</a>'
    return ''


def percent(value):
    return "unknown" if value is None else f"{value:.0%}"


def rate(task, event):
    return task.get("success_rates", {}).get(event)


def chart(reports, revisions):
    if not reports:
        return '<p class="muted">No completed evaluations yet.</p>'
    width, height, left, top = 960, 260, 54, 18
    right, bottom = 930, 214
    xmax = max(r["update"] for r in reports)
    x = lambda n: left + (right-left)*n/max(100,xmax)
    y = lambda n: bottom-(bottom-top)*n
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Fixed evaluation success rates">']
    for value in (0,.2,.4,.6,.8,1):
        parts.append(f'<line x1="{left}" x2="{right}" y1="{y(value)}" y2="{y(value)}" stroke="#e1e7ed"/><text x="8" y="{y(value)+4}" font-size="12">{value:.0%}</text>')
    for n in sorted({0, xmax//2, xmax}):
        parts.append(f'<text x="{x(n)}" y="240" font-size="12" text-anchor="middle">{n}</text>')
    series = [("Current course", "#2868bd", "target"), ("Full task / current starts", "#12867b", "current"), ("Full task / original starts", "#a56625", "original")]
    for label,color,key in series:
        values = [(r["update"],r[key]) for r in reports if r.get(key) is not None]
        points = ' '.join(f'{x(n):.1f},{y(v):.1f}' for n,v in values)
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.5"/>')
        for n,v in values:
            parts.append(f'<circle cx="{x(n):.1f}" cy="{y(v):.1f}" r="3" fill="{color}"><title>{esc(label)} at {n}: {v:.0%}</title></circle>')
    for update,status in revisions:
        if status=="applied":
            parts.append(f'<line x1="{x(update)}" x2="{x(update)}" y1="{top}" y2="{bottom}" stroke="#8657af" stroke-dasharray="5 4"><title>Reward activated at update {update}</title></line>')
    parts.append('</svg><p class="legend"><span style="color:#2868bd">● Current course</span><span style="color:#12867b">● Full task / current starts</span><span style="color:#a56625">● Full task / original starts</span><span style="color:#8657af">┆ Reward activation</span></p>')
    return ''.join(parts)


def render(run):
    run = run.resolve()
    if not (run / "config.json").is_file():
        raise ValueError("Select an explicit initialized run")
    config_path = run / "config.json"
    cfg = read(config_path)
    active = read(run / "active_method.json")
    if active.get("configuration"):
        selected = Path(active["configuration"])
        if selected.resolve().is_relative_to(run / "method_revisions"):
            config_path = selected
            cfg = read(config_path)
    status = read(run / "status.json")
    course = status.get("curriculum", {})
    progress = status.get("curriculum_progress", {})
    initialization = read(run / "initialization_manifest.json")
    evaluations=[]
    for p in sorted((run / "evaluations").glob("update_*/report.json")):
        r=read(p)
        if not r.get("tasks") or "update" not in r:
            continue
        c=r.get("curriculum", {})
        task=c.get("tasks", [{}])[0]
        original=c.get("original_tasks", [{}])[0]
        target=c.get("target", "native_success")
        evaluations.append({"update":r["update"], "course":c.get("course", "unknown"),
            "reset":c.get("reset", {}).get("id", "original"), "target":rate(task,target),
            "current":rate(task,"native_success"), "original":rate(original,"native_success"),
            "task":task, "path":p, "reward":r.get("descriptor_hash", "unknown")})
    feedback=[]
    configured_attempt = cfg.get("agent_runtime", {}).get("feedback_method_attempt")
    if configured_attempt and (not isinstance(configured_attempt, str)
            or not configured_attempt.replace("_", "").isalnum()):
        raise ValueError("Invalid configured feedback attempt")
    feedback_folders = sorted((run/"feedback").glob("update_*"))
    feedback_folders += sorted((run/"feedback").glob("update_*/reward_retries/round_*"))
    for folder in sorted(feedback_folders):
        r=read(folder/"report.json")
        canonical = bool(r)
        selected_attempt = folder/"method_attempts"/configured_attempt if configured_attempt else folder
        artifact_dir = Path(r.get("artifact_dir", folder)) if canonical else selected_attempt
        if not artifact_dir.resolve().is_relative_to(folder.resolve()):
            raise ValueError("Feedback artifact directory leaves its round")
        escalation = read(artifact_dir/"escalation_context.json")
        pending = read(artifact_dir/"escalation_action_pending.json")
        if not canonical:
            r = read(artifact_dir/"report.json") or read(artifact_dir/"search_report.json")
        activation=read(folder/"activation.json")
        observed = any((artifact_dir/name).is_file() for name in (
            "agent_context.json", "phase_timings.json", "agent_steps.json", "escalation_context.json",
            "escalation_plan.json", "escalation_action_pending.json"))
        if not r and not activation and not observed:
            continue
        feedback.append({"folder":folder, "report":r, "activation":activation,
            "artifact_dir":artifact_dir, "canonical":canonical, "escalation":escalation,
            "pending":pending, "current_attempt":artifact_dir == selected_attempt})
    revisions=[(item["report"].get("update",item["activation"].get("update",0)),
                item["activation"].get("status")) for item in feedback]
    rows=[]
    for r in reversed(evaluations):
        task=r["task"]
        cells=[str(r["update"]),esc(r["course"]),esc(r["reset"]),percent(r["target"]),
            percent(r["current"]),percent(r["original"])]
        cards=link(run,r["path"].parent/"index.html","Video / evidence")+' '+link(run,r["path"],"JSON")
        cells.append(cards)
        rows.append('<tr>'+''.join('<td>'+c+'</td>' for c in cells)+'</tr>')
    feedback_rows=[]
    for item in reversed(feedback):
        folder,r,a = item["folder"],item["report"],item["activation"]
        artifact_dir, pending, escalation = item["artifact_dir"],item["pending"],item["escalation"]
        checks=r.get("admission_status", r.get("agent_validation", r.get("admission", {})))
        if isinstance(checks,dict): checks=checks.get("status",checks.get("passed","not recorded"))
        links=[]
        for name,label in [("agent_steps.html","Diagnosis / decision / changes"),("report.json","Decision / checks"),
            ("search_report.json","Proposal record"),("phase_timings.json","Phase status"),
            ("temporal_review.json","Diagnosis"),("delta.json","Reward diff"),("activation.json","Activation"),
            ("trial_review.json","Trial review"),("agent_trial_review.json","Bounded review"),
            ("admission_receipt.json","Admission receipt"),("retrieval_snapshot.json","Memory retrieval"),
            ("memory_compatibility_import.json","Memory sources"),
            ("memory_maintenance_before.json","Memory maintenance before"),
            ("memory_maintenance_after.json","Memory maintenance after"),
            ("escalation_context.json","Escalation context"),("escalation_plan.json","Escalation plan"),
            ("escalation_action_pending.json","Pending action / unexecuted")]:
            location = folder/name if name in {"report.json", "activation.json"} else artifact_dir/name
            value=link(run,location,label)
            if value: links.append(value)
        state = r.get("status", "incomplete")
        if not item["canonical"] and r:
            state += " · publication pending"
        escalation_state = "not recorded"
        if escalation:
            escalation_state = f"L{escalation.get('level', '?')} · {escalation.get('trigger') or 'ordinary'}"
        if pending:
            escalation_state += f" · {pending.get('status', 'pending')} · unexecuted"
        elif r.get("escalation_status"):
            escalation_state += " · " + str(r["escalation_status"])
        activation_state = a.get("status", "not activated")
        if pending:
            activation_state = "not activated · pending action" if a.get("status") != "applied" else "inconsistent activation receipt"
        attempt_label = artifact_dir.name if artifact_dir.parent.name == "method_attempts" else "original"
        if folder.parent.name == "reward_retries":
            attempt_label = folder.name + " / " + attempt_label
        cells=[esc(r.get("update", a.get("update", folder.name.removeprefix("update_")))),esc(attempt_label),
            esc(state),esc(escalation_state),esc(checks),esc(activation_state),esc(str(a.get("active_descriptor_hash",''))[:12]),
            ' · '.join(links)]
        feedback_rows.append('<tr>'+''.join('<td>'+c+'</td>' for c in cells)+'</tr>')
    latest=evaluations[-1] if evaluations else {}
    cards=[("Status",status.get("status","prepared")),("Update",f"{status.get('last_logged_update',0)} / {cfg['updates']}"),
        ("Course / reset",f"{course.get('course','open_alignment')} / {course.get('reset',{}).get('id','near')}"),
        ("Passing streak",f"{progress.get('consecutive_passes',0)} / 2"),
        ("Evaluations without advancement",f"{progress.get('no_promotion_count',0)} / 5"),
        ("Feedback model",cfg['feedback']['model'])]
    if active:
        cards.append(("Method revision", active.get("revision", "unknown")))
    if progress.get('course_origin'):
        origin = progress['course_origin']
        cards.append(("Learning origin / retry", f"checkpoint {origin['learning_origin_update']} / {origin.get('retry_number', 'curriculum revision')}"))
        cards.append(("Updates since restart", str(max(0, status.get('last_logged_update', 0)-origin['global_start_update']))))
    if 'attempt_no_advancement_count' in progress:
        cards.append(("Attempt without advancement", f"{progress['attempt_no_advancement_count']} / 5"))
    memory_policy = cfg.get("agent_runtime", {}).get("memory")
    if memory_policy:
        cards.append(("Memory text budget", f"{memory_policy['token_budget']:,} reference tokens"))
        if memory_policy.get("preferred_token_budget"):
            cards.append(("Preferred memory budget", f"{memory_policy['preferred_token_budget']:,} reference tokens"))
    observed_escalations = [item["escalation"] for item in feedback if item["current_attempt"] and item["escalation"]]
    if observed_escalations:
        observed = observed_escalations[-1]
        cards.append(("Observed escalation", f"L{observed.get('level', '?')} · " +
            ("structural revision required" if observed.get("active") else "inactive / gated")))
    curriculum_rows = []
    for response_file in sorted((run/'comparisons').glob('curriculum_review*/diagnosis/response.json')):
        response = read(response_file)
        result = read(response_file.parent.parent/'result.json')
        curriculum_rows.append('<li>'+link(run, response_file.parent/'index.html', response_file.parent.parent.name)
            +' — '+esc(response.get('decision', 'pending'))+'; selected: '+esc(result.get('selected') or 'pending / none')+'</li>')
    active_folder = Path(status.get('active_feedback_dir', run/'feedback'))
    active_link = link(run, active_folder/'index.html', 'Current curriculum diagnosis') if status.get('active_stage') == 'curriculum-revise' else ''
    curriculum_html = ('<section><h2>Curriculum review</h2><p>'+esc(status.get('status', ''))+' · '+active_link+'</p><ul>'
                       +''.join(curriculum_rows)+'</ul></section>') if curriculum_rows or status.get('active_stage') == 'curriculum-revise' else ''
    if status.get('active_course_reward_loop'):
        loop = Path(status['active_course_reward_loop'])
        preselection = read(loop/'preselection.json')
        progress = read(loop/'progress.json')
        links = [link(run, p, '/'.join(p.parts[-5:-1]))
                 for p in sorted((loop/'generation').glob('*/*/index.html'))]
        curriculum_html += ('<section><h2>Course reward loop</h2><p>'+esc(status.get('status', ''))
            +' · origin '+esc(status.get('learning_origin_update', '?'))+' · reward round '
            +esc(status.get('nested_reward_round', '?'))+'</p><p>'+esc(preselection.get('decision', ''))
            +'</p><p>'+esc(', '.join(preselection.get('candidates', [])))+'</p><p>'
            +' · '.join(links)+'</p><p>'+link(run, loop/'progress.json', 'Results and failure counters')+'</p></section>')
    dashboard='''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="30"><title>CADRE CADRE · Run</title><style>
body{margin:0;background:#f4f7fa;color:#172b40;font:15px/1.6 system-ui,sans-serif}header{padding:24px 5%;background:#153047;color:white}h1{font-size:22px;overflow-wrap:anywhere}main{max-width:1350px;margin:auto;padding:22px}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}.card,section{background:white;border:1px solid #dbe3ec;border-radius:8px;padding:16px;margin-bottom:16px}.card strong{display:block;font-size:20px}.muted,small{color:#597087}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:13px}td,th{padding:10px;border-bottom:1px solid #e0e7ee;text-align:left}a{color:#2366b0}svg{width:100%;height:auto}.legend{display:flex;gap:20px;flex-wrap:wrap;font-size:13px}code{font-size:12px;overflow-wrap:anywhere}h2{font-size:18px}@media(max-width:700px){.cards{grid-template-columns:1fr 1fr}}
</style></head><body><header><small style="color:#c5e4f2">CADRE / OBSERVED RUN</small><h1>__RUN__</h1></header><main>__CARDS____CURRICULUM__<section><h2>Fixed evaluation metrics</h2><p class="muted">The course metric changes at promotion; full-task metrics retain their definition. Reward return is not compared across reward versions. Continued-training effects are observational.</p>__CHART__</section><section><h2>Feedback rounds</h2><p class="muted">Incomplete rows use the configured current method attempt. Pending actions are unexecuted; a proposal is not reward activation.</p><div class="scroll"><table><thead><tr><th>Update</th><th>Attempt</th><th>Proposal</th><th>Escalation</th><th>Admission</th><th>Activation</th><th>Active reward</th><th>Records</th></tr></thead><tbody>__FEEDBACK__</tbody></table></div></section><section><h2>Evaluations</h2><div class="scroll"><table><thead><tr><th>Update</th><th>Course</th><th>Reset</th><th>Course success</th><th>Full task / current</th><th>Full task / original</th><th>Evidence</th></tr></thead><tbody>__EVALS__</tbody></table></div></section><section><h2>Initialization and method</h2><p>Fresh policy, seed __SEED__. Imported R0; no inherited checkpoint or feedback memory.</p><p>Initial reward: <code>__HASH__</code></p><p>__LINKS__</p></section><small>Updated __TIME__. Reloads every 30 seconds. Unknown and pending values are not successes.</small></main></body></html>'''
    replacements={"__CURRICULUM__":curriculum_html,"__RUN__":esc(run.name),"__CARDS__":'<div class="cards">'+''.join(f'<div class="card"><small>{esc(k)}</small><strong>{esc(v)}</strong></div>' for k,v in cards)+'</div>',
        "__CHART__":chart(evaluations,revisions),"__FEEDBACK__":''.join(feedback_rows) or '<tr><td colspan="8">No feedback artifacts for the configured method yet.</td></tr>',
        "__EVALS__":''.join(rows) or '<tr><td colspan="7">No completed evaluation yet.</td></tr>',
        "__SEED__":str(cfg['seed']),"__HASH__":esc(initialization.get('initial_reward_canonical_sha256','unknown')),
        "__LINKS__":' · '.join(value for filename,label in [(run/'initialization_manifest.json','Initialization'),(config_path,'Configuration'),(Path(active.get('method_manifest',run/'method_manifest.json')),'Method'),(Path(active.get('source_snapshot',run/'source_snapshot.json')),'Source snapshot'),(run/'status.json','Status')] if (value := link(run,filename,label))),
        "__TIME__":datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}
    for key,value in replacements.items(): dashboard=dashboard.replace(key,value)
    target=run/"index.html"; temporary=target.with_name(f'.index.{os.getpid()}.tmp')
    temporary.write_text(dashboard);temporary.replace(target)
    print(json.dumps({"run":str(run),"evaluations":len(evaluations),"feedback_rounds":len(feedback),"output":str(target)}))


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--run',required=True,type=Path)
    args=parser.parse_args();render(args.run)


if __name__=='__main__': main()
