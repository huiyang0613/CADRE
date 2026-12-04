#!/usr/bin/env python3
"""Check the configured model transport without task evidence or generation."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import time


def agent_transport():
    spec=importlib.util.spec_from_file_location('preflight_agent_transport',
        Path(__file__).resolve().parents[1]/'runtime/source/cadre/framework/agent_transport.py')
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    cfg=json.loads(args.config.read_text()); options=cfg['feedback']
    folder=args.output.resolve(); folder.mkdir(parents=True,exist_ok=False)
    schema={'type':'object','properties':{'ready':{'type':'boolean'}},'required':['ready'],'additionalProperties':False}
    (folder/'response.schema.json').write_text(json.dumps(schema))
    prompt='Transport health check only. Return {"ready": true}. Do not use tools, inspect files, train, diagnose a task, or generate a reward.'
    (folder/'prompt.txt').write_text(prompt)
    transport=agent_transport()
    transport.validate(options,agent_runtime=bool(cfg.get('agent_runtime')))
    command=transport.command(options,schema=folder/'response.schema.json',response=folder/'response.json',workdir=folder)
    started_utc=datetime.now(timezone.utc).isoformat()
    started=time.monotonic()
    result=subprocess.run(command,input=transport.stdin(options,prompt),text=True,capture_output=True,timeout=120,
        **transport.process_options(options,folder))
    (folder/'stdout.jsonl').write_text(result.stdout);(folder/'stderr.log').write_text(result.stderr)
    if result.returncode==0: transport.collect_response(options,result.stdout,folder/'response.json')
    events=transport.events(result.stdout)
    response=json.loads((folder/'response.json').read_text()) if (folder/'response.json').exists() else {}
    external=any(transport.tool_event(e) for e in events)
    resolved=transport.resolved_model(events)
    receipt={'schema':'cadre.provider_preflight.v1','purpose':'transport_health_check',
        'requested_model':options['model'],'resolved_model':resolved,'provider':options['provider'],
        'requested_effort':options.get('effort') or (transport.DEFAULT_CODEX_EFFORT if transport.provider(options)=='codex_cli' else None),
        **transport.identity(options),
        'started_utc':started_utc,'duration_seconds':time.monotonic()-started,
        'returncode':result.returncode,'usage':[u for u in map(transport.usage,events) if u is not None],
        # A provider that reports its served model must serve the requested one.
        'passed':result.returncode==0 and response.get('ready') is True and not external
            and resolved in (None,options['model']),
        'tool_access_observed':external,'task_data_used':False,'reward_generation_performed':False,
        'eligible_for_feedback_memory':False}
    (folder/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))
    raise SystemExit(0 if receipt['passed'] else 1)


if __name__=='__main__':main()
