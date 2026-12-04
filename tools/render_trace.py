#!/usr/bin/env python3
"""Render an explicitly supplied trace as a self-contained, read-only HTML report.

Defaults to the synthetic example. Reads only its JSON input; never discovers
runs, memory, logs or checkpoints. Standard library only; no network or training.
"""
from __future__ import annotations

import argparse
from collections import Counter
import html
from html.parser import HTMLParser
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
VIEWER_VERSION = "cadre.offline_viewer.v3"
LAYERS = {"framework", "agent", "skill", "tool", "provider"}


def validate(data):
    if data.get("schema_version") != "cadre.agent_steps.v1":
        raise ValueError("Unsupported trace schema")
    if data.get("origin") not in {"synthetic", "observed"}:
        raise ValueError("Declare origin as synthetic or observed")
    if not isinstance(data.get("scope"), str) or not data["scope"]:
        raise ValueError("A nonempty scope statement is required")
    steps = data.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError("Trace must contain a nonempty steps array")
    by_id = {}
    for step in steps:
        if not isinstance(step.get("step_id"), str) or not step["step_id"] or step["step_id"] in by_id:
            raise ValueError("Each step needs a unique, nonempty string ID")
        if step.get("layer") not in LAYERS:
            raise ValueError("Unknown step layer")
        for key in ("kind", "name", "status"):
            if not isinstance(step.get(key), str):
                raise ValueError(f"Step requires string {key}")
        value = step.get("duration_ms")
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                  or not math.isfinite(value) or value < 0):
            raise ValueError("duration_ms must be finite and nonnegative, or null")
        by_id[step["step_id"]] = step
    for step in steps:
        current, seen = step, {step["step_id"]}
        while current.get("parent_step_id") is not None:
            parent = current["parent_step_id"]
            if parent not in by_id or parent in seen:
                raise ValueError("Missing parent or cycle in step hierarchy")
            seen.add(parent)
            current = by_id[parent]


HTML = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'none'; base-uri 'none'; form-action 'none'">
<title>CADRE CADRE · Agent Steps</title>
<style>
:root{--bg:#f5f7fa;--ink:#172738;--muted:#536579;--line:#dbe3eb;--blue:#285fb7;--teal:#087569;--amber:#8c5716;--purple:#6953a1}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.65 system-ui,-apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif}button,input,select{font:inherit}button{cursor:pointer}button:focus-visible,input:focus-visible,select:focus-visible{outline:3px solid #88b4ef;outline-offset:3px}header{background:#132638;color:#fff;padding:32px max(22px,calc((100vw - 1380px)/2));border-bottom:5px solid #30b7a5}header p{color:#d4e0ec;margin:8px 0;max-width:1100px}.eyebrow{font-size:12px;letter-spacing:.12em;color:#9bddcf;font-weight:700}h1{font-size:29px;line-height:1.3;margin:8px 0 12px}main{max-width:1420px;margin:auto;padding:24px}.muted{color:var(--muted)}.small{font-size:12px}.mono,code{font:12px/1.6 ui-monospace,monospace;overflow-wrap:anywhere}.notice{background:#fff5df;border-left:4px solid #cd913a;padding:14px 18px;border-radius:6px;margin-bottom:18px}.notice p{margin:4px 0}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-bottom:18px}.card,.panel{background:white;border:1px solid var(--line);border-radius:11px}.card{padding:16px 18px}.card strong{display:block;font-size:25px;line-height:1.4;font-variant-numeric:tabular-nums}.card .label{font-size:12px;color:var(--muted)}.workspace{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(350px,1fr);gap:18px;align-items:start}.panel{padding:20px;margin-bottom:18px}.panel h2{font-size:18px;margin:0 0 8px}.panel h3{font-size:15px;margin:18px 0 8px}.panel p{margin:8px 0}.filters{display:flex;gap:8px;flex-wrap:wrap;margin:15px 0 9px}.filters input{flex:1;min-width:160px}.filters input,.filters select{padding:7px 10px;border:1px solid #b9c7d6;border-radius:6px;background:white;color:var(--ink)}.checks{display:flex;gap:12px;flex-wrap:wrap;font-size:13px;margin-bottom:10px}.checks input{accent-color:var(--blue)}.button{border:1px solid #bfcddd;border-radius:6px;background:#fff;padding:6px 11px;color:var(--blue);font-size:12px}.step{width:100%;display:grid;grid-template-columns:minmax(0,1fr) 78px;gap:10px;text-align:left;border:1px solid var(--line);border-left:4px solid #8291a3;border-radius:7px;background:#fff;margin:7px 0;padding:10px 12px;color:var(--ink)}.step:hover{background:#f7faff;border-color:#82a5d1}.step[aria-pressed="true"]{border-color:var(--blue);box-shadow:0 0 0 1px var(--blue);background:#f0f5fe}.step.context{opacity:.65}.step.framework{border-left-color:var(--blue)}.step.agent{border-left-color:var(--teal)}.step.skill{border-left-color:#b97c25}.step.tool{border-left-color:#548755}.step.provider{border-left-color:var(--purple)}.step .name{font-weight:650;overflow-wrap:anywhere}.step .sub{font-size:12px;color:var(--muted)}.duration{font-size:13px;text-align:right;font-variant-numeric:tabular-nums}.bar{height:4px;background:#e4ebf4;border-radius:2px;margin-top:5px;overflow:hidden}.bar span{display:block;height:100%;background:#7199c9}.tag{display:inline-block;padding:2px 9px;border-radius:12px;background:#e8eff8;color:var(--blue);font-size:12px;font-weight:650}.tag.warn{background:#fff0d8;color:var(--amber)}.detail{position:sticky;top:16px;max-height:calc(100vh - 32px);overflow:auto}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f6f9;border:1px solid var(--line);border-radius:7px;padding:13px;font:12px/1.6 ui-monospace,monospace;max-height:420px;overflow:auto}.kv{display:grid;grid-template-columns:105px minmax(0,1fr);gap:7px;font-size:13px;margin:14px 0}.kv dt{color:var(--muted)}.kv dd{margin:0;overflow-wrap:anywhere}.two{display:grid;grid-template-columns:1fr 1fr;gap:18px}table{border-collapse:collapse;width:100%;font-size:13px;margin:10px 0}th,td{text-align:left;vertical-align:top;border-bottom:1px solid var(--line);padding:9px 7px;font-variant-numeric:tabular-nums}th{font-size:12px;color:var(--muted)}.scroll{overflow-x:auto}details{margin:10px 0}summary{cursor:pointer;color:var(--blue);font-size:13px}.facts{padding-left:20px;font-size:14px}.facts li{margin:7px 0}footer{font-size:12px;color:var(--muted);padding-bottom:25px}.empty{text-align:center;padding:25px;color:var(--muted)}#count{min-height:20px}
@media(max-width:1000px){.workspace{grid-template-columns:1fr}.detail{position:static;max-height:none}.cards{grid-template-columns:1fr 1fr}}@media(max-width:650px){main{padding:13px}header{padding:24px 17px}h1{font-size:24px}.panel{padding:14px}.two{grid-template-columns:1fr}.cards{gap:8px}.card{padding:12px}.card strong{font-size:22px}.step{padding:9px 8px}.kv{grid-template-columns:90px 1fr}}@media print{header{background:#fff;color:var(--ink)}header p,.eyebrow{color:var(--muted)}.workspace,.two{display:block}.detail{position:static;max-height:none}.filters,.checks,.button{display:none}body{background:white}.panel{break-inside:avoid}}
</style>
</head>
<body>
<header><div class="eyebrow">CADRE / LOCAL CADRE VIEWER</div><h1 id="title">Agent Steps</h1><p id="scope"></p><div class="mono" id="session"></div></header>
<main>
<noscript><div class="notice">Enable JavaScript to filter and inspect steps. This report is self-contained; source data is available in the matching JSON file.</div></noscript>
<div class="notice" id="origin"></div>
<section class="cards" id="cards" aria-label="Trace overview"></section>
<div class="workspace">
<section class="panel"><h2>Steps and duration</h2><p class="small muted">Bars show recorded duration, not start times. Parent and child durations may overlap; missing values remain unknown.</p>
<div class="filters"><input id="search" type="search" placeholder="Search name, kind, ID or summary" aria-label="Search steps"><select id="status" aria-label="Filter status"><option value="all">All statuses</option><option value="unknown">duration unknown</option><option value="pending">Pending / not run / insufficient coverage</option></select></div>
<div class="checks" id="layers"></div><div class="small muted" id="count" aria-live="polite"></div><div id="trace"></div>
</section>
<aside class="panel detail"><h2 id="detail-title">Select a step</h2><div id="detail"></div></aside>
</div>
<div class="two">
<section class="panel"><h2>Model usage</h2><p class="small muted">Totals use agent.invoke records only. Cached input and reasoning tokens are subsets; provider child usage is not counted twice. Missing values remain unknown; billing is not estimated.</p><div class="scroll"><table id="usage"><thead><tr><th>Invocation</th><th>input</th><th>cached input</th><th>output</th><th>Amount</th></tr></thead><tbody></tbody></table></div></section>
<section class="panel"><h2>Versions and context</h2><dl class="kv" id="versions"></dl><p class="small muted">Only the supplied JSON is read. Artifact references are displayed without opening their targets.</p></section>
</div>
<section class="panel" id="candidate-panel"><h2>Candidate, checks and review</h2><div id="candidate"></div></section>
<section class="panel"><h2>Reviewing agent behavior</h2><ul class="facts"><li>Use observed traces to identify redundant discovery, loading or calls. Synthetic steps are examples, not findings.</li><li>Separate agent claims, executed checks and unrun checks. A proposal is not activation permission.</li><li>Without timestamps, analyze nesting and recorded duration only; do not infer reasoning or wait times.</li><li>Unrecorded events remain unobserved; trace absence does not prove session-wide absence.</li><li>Keep pending, insufficient coverage and unknown distinct from success.</li></ul><details><summary>Recorded coverage and scope</summary><pre id="coverage"></pre></details></section>
<footer id="footer"></footer>
</main>
<script id="trace-data" type="application/json">__DATA__</script>
<script>
'use strict';
const payload=JSON.parse(document.getElementById('trace-data').textContent), data=payload.trace, steps=data.steps;
const $=id=>document.getElementById(id), names={framework:'Framework',agent:'Model invocation',skill:'Skill',tool:'Tool',provider:'Provider'};
const byId=new Map(steps.map(step=>[step.step_id,step]));
const number=value=>typeof value==='number'?value.toLocaleString('en-US'):'unknown';
const duration=value=>typeof value==='number'?(value/1000).toFixed(value<1000?3:1)+' s':'unknown';
const maxDuration=Math.max(...steps.map(step=>step.duration_ms||0),1);
let selected=steps.find(step=>step.kind==='agent.invoke')?.step_id||steps[0].step_id;
function el(tag,text,cls){const node=document.createElement(tag);if(text!==undefined)node.textContent=text;if(cls)node.className=cls;return node;}
function append(parent,...children){for(const child of children)parent.appendChild(child);return parent;}
function pair(parent,key,value){append(parent,el('dt',key),el('dd',value==null?'unknown':String(value)));}
function raw(parent,value,label='Raw record'){const details=el('details');append(details,el('summary',label),el('pre',JSON.stringify(value,null,2)));append(parent,details);}
function pending(step){return ['pending','not_run','insufficient_coverage','synthetic_incomplete'].includes(step.status);}
function renderTrace(){
 const query=$('search').value.trim().toLowerCase(),status=$('status').value;
 const enabled=new Set([...document.querySelectorAll('[data-layer]:checked')].map(input=>input.dataset.layer));
 const matched=new Set(steps.filter(step=>enabled.has(step.layer)&&(!query||JSON.stringify(step).toLowerCase().includes(query))&&(status==='all'||status==='unknown'&&step.duration_ms==null||status==='pending'&&pending(step))).map(step=>step.step_id));
 const visible=new Set(matched);for(const id of matched){let parent=byId.get(id).parent_step_id;while(parent){visible.add(parent);parent=byId.get(parent).parent_step_id;}}
 $('trace').replaceChildren();
 function walk(parent,depth){for(const step of steps.filter(item=>(item.parent_step_id||null)===parent)){
  if(!visible.has(step.step_id))continue;
  const button=el('button',undefined,'step '+step.layer+(!matched.has(step.step_id)?' context':''));button.type='button';button.dataset.step=step.step_id;button.style.marginLeft=(depth*14)+'px';button.style.width='calc(100% - '+(depth*14)+'px)';button.setAttribute('aria-pressed',String(selected===step.step_id));
  const content=el('div');append(content,el('div',step.name,'name'),el('div',step.kind+' · '+step.status+(!matched.has(step.step_id)?' · parent context':''),'sub'));
  const right=el('div',duration(step.duration_ms),'duration');if(step.duration_ms!=null){const bar=el('div',undefined,'bar'),fill=el('span');fill.style.width=Math.max(.8,100*step.duration_ms/maxDuration)+'%';append(bar,fill);append(right,bar);}
  append(button,content,right);button.addEventListener('click',()=>select(step.step_id));append($('trace'),button);walk(step.step_id,depth+1);
 }}walk(null,0);
 $('count').textContent=matched.size+' / '+steps.length+' matching steps; '+(visible.size-matched.size)+' parent steps shown for context.';
 if(!matched.size)append($('trace'),el('p','No matches. Clear filters to show all steps.','empty'));
}
function renderDetail(step){
 $('detail-title').textContent=step.name;const body=$('detail');body.replaceChildren();append(body,el('span',data.origin==='synthetic'?'SYNTHETIC':'OBSERVED','tag warn'),el('p',step.summary||'No summary provided.'));
 const kv=el('dl',undefined,'kv');for(const [key,value] of [['step ID',step.step_id],['Layer',names[step.layer]],['Kind',step.kind],['Parent',step.parent_step_id||'None (root)'],['Status',step.status],['duration',duration(step.duration_ms)],['started_at',step.started_at],['ended_at',step.ended_at],['Source sequence',step.source_sequence]])pair(kv,key,value);append(body,kv);
 if(step.layer==='provider')append(body,el('p','Provider events expose recorded metadata, not private reasoning. Child usage is excluded from totals.','small muted'));
 if(pending(step))append(body,el('p','This status does not establish successful activation or a completed review.','notice small'));
 if(step.usage)raw(body,step.usage,data.origin==='synthetic'?'Usage (fictional)':'Recorded usage (billing unverified)');
 if(step.candidate_ref){const button=el('button','View candidate '+step.candidate_ref,'button');button.type='button';button.addEventListener('click',()=>$('candidate-panel').scrollIntoView({behavior:'smooth'}));append(body,button);}
 raw(body,step);
}
function select(id){selected=id;renderTrace();renderDetail(byId.get(id));}
$('title').textContent=data.feedback_summary ? 'Feedback · Update '+data.feedback_summary.update : data.title||'Agent Steps';$('scope').textContent=data.scope;$('session').textContent=data.session_id||'session unknown';
append($('origin'),el('strong',data.origin==='synthetic'?'Synthetic example: all steps, usage and results are fictional.':'Observed trace: provenance is declared by the input and not independently verified.'),el('p',data.origin==='synthetic'?'Viewer demonstration only. No agent calls, training or historical data were used.':'Displays supplied records without filling gaps, network access or changes to the input.','small'));
const calls=steps.filter(step=>step.kind==='agent.invoke'),unknown=steps.filter(step=>step.duration_ms==null).length;
const inputTotal=calls.length>0&&calls.every(call=>typeof call.usage?.input_tokens==='number')?calls.reduce((sum,call)=>sum+call.usage.input_tokens,0):null;
for(const [label,value,note] of [['Steps',String(steps.length),'Grouped by parent links'],['Model invocations',String(calls.length),data.origin==='synthetic'?'Fictional calls':'Recorded agent.invoke events'],['Invocation input tokens',number(inputTotal),'agent.invoke only; no child duplicates'],['duration unknown',String(unknown),'Unknown does not mean zero']]){const card=el('div',undefined,'card');append(card,el('div',label,'label'),el('strong',value),el('div',note,'small muted'));append($('cards'),card);}
for(const [layer,name] of Object.entries(names)){const label=el('label'),input=el('input');input.type='checkbox';input.checked=true;input.dataset.layer=layer;input.addEventListener('change',renderTrace);append(label,input,document.createTextNode(' '+name));append($('layers'),label);}
const reset=el('button','Clear filters','button');reset.type='button';reset.addEventListener('click',()=>{$('search').value='';$('status').value='all';for(const input of document.querySelectorAll('[data-layer]'))input.checked=true;renderTrace();});append($('layers'),reset);
for(const call of calls){const tr=el('tr'),usage=call.usage||{};for(const value of [call.name,number(usage.input_tokens),number(usage.cached_input_tokens),number(usage.output_tokens),number(usage.billing_amount)])append(tr,el('td',value));append($('usage').querySelector('tbody'),tr);}
for(const [key,value] of Object.entries(data.versions||{}))pair($('versions'),key,value===null?'unknown / not imported':value);
const candidate=data.candidate;if(candidate){const kv=el('dl',undefined,'kv');for(const [key,value] of Object.entries(candidate))if(!Array.isArray(value))pair(kv,key,value);append($('candidate'),kv);const table=el('table'),head=el('tr');for(const name of ['Check','Status','Note'])append(head,el('th',name));append(table,head);for(const check of candidate.checks||[]){const tr=el('tr');for(const value of [check.name,check.status,check.note])append(tr,el('td',value));append(table,tr);}append($('candidate'),table);raw($('candidate'),candidate,'Raw candidate');}else append($('candidate'),el('p','No candidate or trial record supplied.'));
$('coverage').textContent=JSON.stringify({origin:data.origin,scope:data.scope,coverage:data.coverage},null,2);$('footer').textContent=payload.viewer_version+' · Input: '+payload.input_name+' · Offline report; no telemetry, external resources or training.';
$('search').addEventListener('input',renderTrace);$('status').addEventListener('change',renderTrace);select(selected);
</script>
</body>
</html>
'''


class ReportParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.external_resources = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            if attrs["id"] in self.ids:
                raise ValueError("Duplicate HTML ID")
            self.ids.add(attrs["id"])
        if "src" in attrs or (tag == "link" and "href" in attrs):
            self.external_resources.append((tag, attrs))


def reward_comparison_view(summary):
    esc = lambda value: html.escape(str(value))
    rewards = summary.get('reward_comparisons', [])
    if not rewards:
        return ''
    learner = summary.get('learner_reward') or {}
    objective, contract = learner.get('objective') or {}, learner.get('contract') or {}
    parts = ['<section class="panel" id="reward-comparison"><h2>Original reward vs modified reward</h2>']
    parts.append('<p class="small muted">Original: the reward at this diagnosis boundary. Modified: the candidate. '
        'Helper names refer to the complete programs below.</p>')
    if learner.get('course'):
        parts.append('<p>Course: <strong>'+esc(learner['course'])+'</strong></p>')
    full_task = learner.get('course') == 'full_task' or bool(objective.get('full_task_aggregation'))
    if full_task:
        parts.append('<p>Training reward: <code>'+esc(objective.get('full_task_aggregation') or
            'sum of dependency-gated stage scores')+'</code></p>')
    elif objective.get('prefix_reward'):
        parts.append('<p>Training reward: <code>'+esc(objective['prefix_reward'])+'</code></p>')
    terms = [] if full_task else [str(weight)+' * '+name for name, weight in
        zip(objective.get('credit_diagnostics') or [], objective.get('weights') or []) if weight]
    if terms:
        parts.append('<p><code>Phi = '+esc(' + '.join(terms))+'</code></p>')
    if contract.get('gamma') is not None:
        parts.append('<p class="small muted">Discount: '+esc(contract['gamma'])+
            ('' if full_task else ' · Subgoal bonus: '+esc(contract.get('subgoal_bonus', 'unknown')))+ '</p>')
    if objective.get('note'):
        parts.append('<p class="small muted">'+esc(objective['note'])+'</p>')
    def table(rows, first):
        return ('<div class="scroll"><table class="reward-formulas"><thead><tr><th>'+first+
            '</th><th>Original reward</th><th>Modified reward</th></tr></thead><tbody>'+''.join(
                '<tr><td><code>'+esc(row['name'])+'</code>'+
                ('<br><small>Weight: '+esc(row['weight'])+'</small>' if row.get('weight') is not None else '')+
                '</td><td><pre>'+esc(row['before'])+'</pre></td><td><pre>'+esc(row['after'])+'</pre></td></tr>'
                for row in rows)+'</tbody></table></div>')
    for reward in rewards:
        title = ('L'+str(reward['level'])+' · ') if reward.get('level') else ''
        title += reward['stage']
        parts.append('<h3>'+esc(title)+'</h3>'+table(reward['components'], 'Component of Phi / score'))
        helpers = reward.get('changed_helpers', [])
        if helpers:
            helper_table = table(helpers, 'Changed definition')
            parts.append(helper_table if len(helpers) <= 3 else '<details><summary>Changed helper definitions ('+
                str(len(helpers))+')</summary>'+helper_table+'</details>')
        parts.append('<details><summary>Complete original and modified reward programs</summary><div class="two">'+
            '<div><h3>Original reward</h3><pre>'+esc(json.dumps(reward['original_program'], indent=2, ensure_ascii=False))+
            '</pre></div><div><h3>Modified reward</h3><pre>'+esc(json.dumps(reward['modified_program'], indent=2, ensure_ascii=False))+
            '</pre></div></div></details>')
    parts.append('</section>')
    return ''.join(parts)


def feedback_overview(summary):
    esc = lambda value: html.escape(str(value))
    diagnoses = []
    for item in summary.get('diagnoses', []):
        diagnoses.append('<tr><td>'+esc(item.get('stage', ''))+'</td><td>'+esc(item['case'].replace('_', ' '))+
            '</td><td>'+esc(item.get('finding') or 'No finding recorded.')+
            '<details><summary>Hypothesis</summary>'+esc(item.get('hypothesis') or 'Unknown')+'</details></td></tr>')
    state = summary.get('decision', {})
    validated = summary.get('diagnosis_validated', False)
    diagnostic_note = '' if validated else '<p class="muted">Draft or incomplete diagnosis; validation has not completed.</p>'
    decision = '<p><strong>'+esc(state.get('decision') or state.get('status', 'Pending'))+'</strong>'
    if state.get('decision'): decision += ' · '+esc(state.get('status'))
    decision += '</p>'
    if state.get('reason'): decision += '<p>'+esc(state['reason'])+'</p>'
    if state.get('errors'): decision += '<p class="muted">'+esc(' '.join(state['errors']))+'</p>'
    changes = []
    for item in summary.get('changes', []):
        label = ('L'+str(item['level'])+' · ') if item.get('level') else ''
        changes.append('<tr><td>'+esc(label+item['stage'])+'<br><code>'+esc(item['path'])+'</code></td><td><code>'+
            esc(item['before'])+'</code></td><td><code>'+esc(item['after'])+'</code></td></tr>')
    change_html = ('<p>'+('Applied to training.' if summary.get('changes_applied') else
        'Candidate rewards; see the run page for branch training status.' if summary.get('reward_comparisons') and
        any(r.get('level') for r in summary['reward_comparisons']) else 'Proposed; activation is not confirmed.')+
        '</p><div class="scroll"><table><thead><tr><th>Reward path</th><th>Before</th><th>After</th></tr></thead><tbody>'+
        ''.join(changes)+'</tbody></table></div>') if changes else '<p>No reward change recorded for this round.</p>'
    comparison = summary.get('comparison') or {}
    if comparison:
        change_html += '<p>Comparison selection: '+esc(comparison.get('selected_level'))+' · '+esc(comparison.get('reason'))+'</p>'
    return ('<section class="panel" id="feedback-overview"><h2>Diagnosis</h2>'+diagnostic_note+
        ('<table><thead><tr><th>Stage</th><th>Issue</th><th>Finding</th></tr></thead><tbody>'+''.join(diagnoses)+'</tbody></table>'
         if diagnoses else '<p>No diagnosis result recorded.</p>')+
        '</section><section class="panel"><h2>Decision</h2>'+decision+
        '</section>'+reward_comparison_view(summary)+
        '<section class="panel"><details><summary>Reward edit paths</summary>'+change_html+'</details></section>')


def render(data, input_name):
    validate(data)
    payload = {"viewer_version": VIEWER_VERSION, "input_name": input_name, "trace": data}
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    encoded = encoded.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    output = HTML.replace("__DATA__", encoded)
    if data.get('feedback_summary'):
        output = output.replace('<title>CADRE CADRE · Agent Steps</title>', '<title>CADRE CADRE · Feedback</title>')
        output = output.replace('<div class="notice" id="origin">',
            feedback_overview(data['feedback_summary'])+
            '<details id="technical-details"><summary>Technical details: steps, evidence and token usage</summary><div class="notice" id="origin">', 1)
        output = output.replace('<footer id="footer"></footer>', '</details><footer id="footer"></footer>', 1)
        output = output.replace('</style>', '#scope,#session{display:none}#technical-details>summary{padding:12px 0}'
            '.reward-formulas{table-layout:fixed}.reward-formulas th:first-child{width:21%}'
            '.reward-formulas pre{margin:0;max-height:260px}</style>', 1)
    parser = ReportParser()
    parser.feed(output)
    if parser.external_resources:
        raise ValueError("Offline report must not load external resources")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "examples/agent_steps.synthetic.json")
    parser.add_argument("--output", type=Path, help="Defaults to the input filename with .html suffix")
    parser.add_argument("--check", action="store_true", help="Validate and render in memory; write nothing")
    parser.add_argument('--feedback-dir', type=Path, help='Explicit public feedback artifacts to summarize; reads no private reasoning')
    args = parser.parse_args()
    source = args.input.resolve()
    output = args.output.resolve() if args.output else source.with_suffix(".html")
    if source == output or output.suffix.lower() != ".html":
        raise ValueError("Output must be a separate .html file")
    data = json.loads(source.read_text(encoding="utf-8"))
    if args.feedback_dir:
        import importlib.util
        filename = ROOT/'runtime/source/cadre/framework/feedback_summary.py'
        module_spec = importlib.util.spec_from_file_location('feedback_summary', filename)
        module = importlib.util.module_from_spec(module_spec); module_spec.loader.exec_module(module)
        data['feedback_summary'] = module.build(args.feedback_dir)
    html = render(data, source.name)
    if not args.check:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(html, encoding="utf-8")
    print(json.dumps({"status": "validated" if args.check else "rendered", "origin": data["origin"],
                      "output": str(output), "step_count": len(data["steps"]),
                      "layers": dict(Counter(step["layer"] for step in data["steps"])),
                      "html_bytes": len(html.encode("utf-8")), "input_files_read": 1 if not args.feedback_dir else None,
                      "auto_discovery_performed": False, "only_explicit_input_read": not bool(args.feedback_dir),
                      "explicit_feedback_directory": str(args.feedback_dir) if args.feedback_dir else None,
                      "external_resources": 0, "training_started": False}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
