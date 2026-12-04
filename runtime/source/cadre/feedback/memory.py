"""Immutable structured case events; large evidence stays in its original run.

Retention of video/trajectory artifacts is deliberately not implemented here.
Recording all revision outcomes does not mean sending all history to the model.
"""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import tempfile

from ..tasks import content_hash, read_json, resolve_output

EVENT_KINDS = {'observation', 'proposal', 'offline_validation', 'regression'}


class MemoryBank:
    def __init__(self, root):
        self.root = resolve_output(root)

    @contextmanager
    def _lock(self):
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / '.lock').open('a') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def events(self):
        events = []
        for path in sorted((self.root / 'events').glob('*.json')):
            record = read_json(path)
            if content_hash(record['payload']) != record['payload_sha256']:
                raise ValueError('Memory event was changed')
            events.append(record)
        return events

    def record(self, event_key, payload):
        if payload.get('kind') not in EVENT_KINDS or not isinstance(payload.get('case_ids'), list):
            raise ValueError('Memory events require a finite kind and explicit case links')
        with self._lock():
            events = self.events()
            digest = content_hash(payload)
            matching = [e for e in events if e['event_key'] == event_key]
            if matching:
                if matching[0]['payload_sha256'] != digest:
                    raise ValueError('An immutable memory event cannot be overwritten')
                return matching[0]
            record = {'schema_version': 'cadre.feedback_memory.v1', 'sequence': len(events),
                      'event_key': event_key, 'payload_sha256': digest, 'payload': payload}
            directory = self.root / 'events'; directory.mkdir(exist_ok=True)
            target = directory / f'{len(events):08d}_{content_hash(event_key)[:16]}.json'
            fd, temporary = tempfile.mkstemp(prefix='.event-', dir=directory)
            try:
                with os.fdopen(fd, 'w') as handle:
                    json.dump(record, handle, ensure_ascii=False, indent=2, allow_nan=False)
                    handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
                os.replace(temporary, target)
            finally:
                if Path(temporary).exists():
                    Path(temporary).unlink()
            return record

    def related(self, case_ids, *, source_tasks, registry_hash, per_case=3):
        """Only typed outcomes, with current source scope, enter agent context."""
        if type(per_case) is not int or per_case < 1 or per_case > 10:
            raise ValueError('Memory retrieval budget must be between 1 and 10 per case')
        selected, count = [], {case: 0 for case in case_ids}
        for event in reversed(self.events()):
            value = event['payload']
            if value.get('registry_hash') != registry_hash or not set(value.get('source_tasks', [])) <= set(source_tasks):
                continue
            relevant = [c for c in value['case_ids'] if c in count and count[c] < per_case]
            if not relevant or value['kind'] == 'observation':
                continue
            item = {key: value[key] for key in ('kind', 'status') if key in value}
            item['case_ids'] = relevant
            for key in ('chain_links', 'regressions'):
                if key in value:
                    item[key] = [row for row in value[key] if row.get('case_id') in relevant]
            selected.append(item)
            for case in relevant:
                count[case] += 1
        return selected
