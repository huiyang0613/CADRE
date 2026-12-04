"""Run-local, indexed feedback memory with bounded, provenance-linked contexts.

Raw events and evidence are permanent. Maintenance only moves derived retrieval
summaries, or removes explicitly unpublished engine caches with proven ownership.
The index is an accelerator, never an authority that can replace missing events.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time

SCHEMA = 'cadre.agent_memory.v1'
ENGINE_VERSION = 'semantic_projection_v3'
SUPPORTED_ENGINES = (ENGINE_VERSION, 'semantic_projection_v4')
KINDS = {'observation', 'proposal', 'offline_validation', 'regression', 'completed_feedback'}
MAX_TOKENS = 16384


from .feedback_errors import FeedbackUnavailableError


class MemoryBudgetExceeded(FeedbackUnavailableError, ValueError):
    """Required experience exceeds this allocation; corruption is a different error."""


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _hash(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def reference_token_count(value):
    """Exact o200k_base text tokens; image/provider overhead is a separate budget."""
    import tiktoken
    return len(tiktoken.get_encoding('o200k_base').encode(_json(value), disallowed_special=()))


def _context_identity(context):
    content = copy.deepcopy(context)
    content.pop('identity', None)
    content.get('budget', {}).pop('tokens', None)
    return _hash(content)


def _seal_context(context):
    context['identity'] = _context_identity(context)
    # The measurement field is excluded from identity, but included in tokens.
    for _ in range(10):
        measured = reference_token_count(context)
        if measured == context['budget'].get('tokens'):
            return context
        context['budget']['tokens'] = measured
    raise ValueError('Memory context token measurement did not converge')


def validate_context(context, *, token_budget=None):
    if (not isinstance(context, dict) or context.get('schema') != SCHEMA + '.context'
            or not isinstance(context.get('task_id'), str)
            or not isinstance(context.get('entries'), list)
            or not isinstance(context.get('coverage'), dict)
            or not isinstance(context.get('budget'), dict)):
        raise ValueError('Invalid memory context schema')
    budget = context['budget']
    limit = budget.get('token_budget')
    if type(limit) is not int or not 1 <= limit <= MAX_TOKENS:
        raise ValueError('Memory token budget must be between 1 and 16384')
    if token_budget is not None and (type(token_budget) is not int or not 1 <= token_budget <= MAX_TOKENS
                                      or limit != token_budget):
        raise ValueError('Memory context declared token budget changed')
    if context.get('identity') != _context_identity(context):
        raise ValueError('Memory context identity changed')
    measured = reference_token_count(context)
    if budget.get('tokens') != measured or measured > limit or budget.get('tokenizer') != 'o200k_base':
        raise ValueError('Memory context token budget or measurement is invalid')
    return context


def _atomic(filename, value):
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.memory-write-', dir=filename.parent)
    try:
        with os.fdopen(fd, 'w') as handle:
            handle.write(_json(value) + '\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, filename)
        directory = os.open(filename.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if Path(temporary).exists():
            Path(temporary).unlink()


def _ranges(values):
    result = []
    for value in sorted(set(values)):
        if result and value == result[-1][1] + 1:
            result[-1][1] = value
        else:
            result.append([value, value])
    return result


def _evidence(refs):
    groups, other = {}, []
    for ref in refs:
        match = re.fullmatch(r'(.*):(\d+)', str(ref))
        if match:
            groups.setdefault(match[1], []).append(int(match[2]))
        else:
            other.append(ref)
    return {'count': len(refs), 'sha256': _hash(refs),
            'step_ranges': {key: _ranges(steps) for key, steps in sorted(groups.items())},
            **({'other': other} if other else {})}


def _compact_case(case, revision):
    # Keep semantic text intact. Only repetitive physical-evidence references are
    # compressed; original order/hash and full content remain in the raw source.
    result = copy.deepcopy(case)
    if 'evidence_refs' in result:
        result['evidence_refs'] = _evidence(result['evidence_refs'])
    for window in result.get('evidence_windows', []):
        if 'evidence_refs' in window:
            refs = window.pop('evidence_refs')
            window['evidence_count'] = len(refs)
            window['evidence_refs_sha256'] = _hash(refs)
    if revision:
        result['revision'] = copy.deepcopy(revision)
    return result


def _compact_prior_issues(issues):
    result = copy.deepcopy(issues)
    for issue in result:
        if isinstance(issue.get('evidence_refs'), list):
            issue['evidence_refs'] = _evidence(issue['evidence_refs'])
    return result


def _compact_course(course):
    result = copy.deepcopy(course)
    if isinstance(result, dict) and isinstance(result.get('reset'), dict):
        distribution = result['reset'].get('distribution')
        if isinstance(distribution, dict) and 'archived_value_sha256' not in distribution:
            result['reset']['distribution'] = {key: distribution[key] for key in
                ('mode', 'profile_hash', 'test_snapshots_used_for_training') if key in distribution}
            result['reset']['distribution']['archived_value_sha256'] = _hash(distribution)
    return result


def _compact_trial_spec(spec, cases):
    if not isinstance(spec, dict):
        return copy.deepcopy(spec)
    result = copy.deepcopy(spec)
    baseline = result.get('baseline_fixed_metrics')
    if isinstance(baseline, dict):
        compact = _compact_course(baseline)
        for cohort in ('tasks', 'original_tasks'):
            for task in compact.get(cohort, []):
                if 'episodes' in task:
                    episodes = task.pop('episodes')
                    task['archived_episodes'] = {'count': len(episodes), 'sha256': _hash(episodes)}
        result['baseline_fixed_metrics'] = compact
    predictions = result.get('predictions')
    if isinstance(predictions, list) and predictions:
        keys = sorted(predictions[0])
        pointers = []
        for prediction in predictions:
            found = next((i for i, case in enumerate(cases)
                if case.get('case_id') == prediction.get('case_id')
                and isinstance(case.get('revision'), dict)
                and {key: case['revision'].get(key) for key in keys} == prediction
                and sorted(prediction) == keys), None)
            if found is None:
                break
            pointers.append('/cases/' + str(found) + '/revision')
        else:
            result['predictions'] = {'encoding': 'local_projection.v1',
                'fields': keys, 'pointers': pointers}
    return result


# Per-episode detail of a trial's fixed baseline evaluation: the evaluated state ids and the population
# distributions. Success rates, event counts and every other aggregate stay in the memory entry.
BASELINE_DETAIL = ('init_indices', 'population_statistics')


def _archive_baseline_detail(summary):
    """Replace measured baseline detail by its hash; used only when the latest round does not fit complete.

    Every case, criterion text, prediction and aggregate metric is kept. The archived values remain in the
    raw event named by the entry (raw_event, payload_sha256)."""
    result = copy.deepcopy(summary)
    carriers = [result, *(result[key] for key in ('trial_review', 'prior_trial_review') if isinstance(result.get(key), dict))]
    metrics = []
    for carrier in carriers:
        spec = carrier.get('trial_spec')
        metrics += [spec.get('baseline_fixed_metrics')] if isinstance(spec, dict) else []
        metrics += [carrier.get(key) for key in ('baseline_fixed_metrics', 'current_fixed_metrics')]
    archived = 0
    for value in metrics:
        for cohort in ('tasks', 'original_tasks') if isinstance(value, dict) else ():
            for task in value.get(cohort) if isinstance(value.get(cohort), list) else ():
                detail = {key: task.pop(key) for key in BASELINE_DETAIL if isinstance(task, dict) and key in task}
                if detail:
                    task['archived_detail'] = {'fields': sorted(detail), 'sha256': _hash(detail)}
                    archived += 1
    if archived:
        result['projection'] = {**result.get('projection', {}), 'retrieval_archived': (
            'The complete round exceeded the memory budget: init_indices and population_statistics of '
            f'{archived} fixed-metric task rows are archived by sha256; their values remain in raw_event.')}
    return result


def source_artifact_refs(summary):
    value = summary.get('source_artifacts', [])
    if isinstance(value, list):
        return value
    if not isinstance(value, dict) or value.get('encoding') != 'common_path_sha256.v1':
        raise ValueError('Unknown memory source-path encoding')
    result = []
    for relative, sha256 in value['rows']:
        if Path(relative).is_absolute() or '..' in Path(relative).parts:
            raise ValueError('Encoded memory source escapes its declared root')
        result.append({'path': str(Path(value['root']) / relative), 'sha256': sha256})
    return result


def _project_summary_v3(summary):
    """V3 removes repeated trial metadata; all diagnostic and criterion text is exact."""
    result = copy.deepcopy(summary)
    result['engine_version'] = ENGINE_VERSION
    result['current_course'] = _compact_course(result.get('current_course'))
    if 'prior_issue_reviews' in result:
        result['prior_issue_reviews'] = _compact_prior_issues(result['prior_issue_reviews'])
    for case in result.get('cases', []):
        windows = case.get('evidence_windows', [])
        for window in windows if isinstance(windows, list) else []:
            refs = window.pop('evidence_refs', None)
            if refs is not None:
                window['evidence_count'] = refs['count'] if isinstance(refs, dict) else len(refs)
                window['evidence_refs_sha256'] = refs['sha256'] if isinstance(refs, dict) else _hash(refs)
    carriers = [result, *(result[key] for key in ('trial_review', 'prior_trial_review')
        if isinstance(result.get(key), dict))]
    has_trial = any(isinstance(carrier.get('trial_spec'), dict) for carrier in carriers)
    if has_trial:
        cases = result.get('cases', [])
        for carrier in carriers:
            if isinstance(carrier.get('trial_spec'), dict):
                carrier['trial_spec'] = _compact_trial_spec(carrier['trial_spec'], cases)
        for case in cases:
            windows = case.get('evidence_windows', [])
            if isinstance(windows, list) and len(windows) > 1:
                columns = sorted(windows[0])
                if all(sorted(row) == columns for row in windows):
                    encoded = {'encoding': 'table.v1', 'columns': columns,
                        'rows': [[row[key] for key in columns] for row in windows]}
                    if reference_token_count(encoded) < reference_token_count(windows):
                        case['evidence_windows'] = encoded
        refs = result.get('source_artifacts', [])
        if isinstance(refs, list) and refs and all(set(ref) == {'path', 'sha256'} for ref in refs):
            root = os.path.commonpath([str(Path(ref['path']).parent) for ref in refs])
            encoded = {'encoding': 'common_path_sha256.v1', 'root': root,
                'rows': [[str(Path(ref['path']).relative_to(root)), ref['sha256']] for ref in refs]}
            if reference_token_count(encoded) < reference_token_count(refs):
                result['source_artifacts'] = encoded
    result['projection'] = {'version': ENGINE_VERSION, 'semantic_texts': 'exact',
        'full_source': 'raw_event payload and source_artifacts; hashes above identify exact originals',
        'encoded_fields': ['/cases/*/evidence_refs', '/prior_issue_reviews/*/evidence_refs'],
        'archived_fields': ['/cases/*/evidence_windows/*/evidence_refs',
                            '/current_course/reset/distribution'],
        'encoding': 'unique reference step ranges; original order and multiplicity remain in hashed sources',
        'window_membership': 'exact update/start/end, count and original reference-list hash retained',
        'recursive_history': False, 'excerpts': []}
    if has_trial:
        result['projection']['trial_metadata'] = ('Prediction pointers resolve against this entry; '
            'select only fields named in the encoding. Window tables and source paths are lossless. '
            'Baseline episode rows and static reset geometry remain in hashed raw sources; aggregate metrics, '
            'all original criterion text, budgets and stop conditions are retained.')
    return result


def project_summary(summary, *, engine_version=ENGINE_VERSION):
    """Keep v3 frozen; v4 removes only independently verified explanatory repeats."""
    if engine_version not in SUPPORTED_ENGINES:
        raise ValueError('Unsupported memory projection engine')
    if (engine_version == 'semantic_projection_v4'
            and summary.get('engine_version') == engine_version
            and summary.get('projection', {}).get('version') == engine_version):
        return copy.deepcopy(summary)
    result = _project_summary_v3(summary)
    if engine_version != ENGINE_VERSION:
        from .memory_projection import compact_explanations
        result = compact_explanations(result, reference_token_count)
    return result


def _compact_trial(value):
    if not isinstance(value, dict):
        return copy.deepcopy(value)
    # Old program trees and long training curves are evidence, not a memory
    # summary. Preserve measured outcomes and original prediction comparisons.
    allowed = {'status', 'update', 'trial_id', 'selected_at_update', 'source_report',
        'source_artifact_dir', 'baseline_descriptor_hash', 'expected_descriptor_hash',
        'observed_descriptor_hash', 'case_ids', 'expected_outcomes', 'case_links',
        'phase_outcomes', 'resolution', 'online_learning_validated', 'attribution',
        'reward_comparability', 'case_outcomes', 'new_blockages', 'context_changed',
        'current_context', 'review_reason', 'outcome', 'same_course_and_reset',
        'original_prediction', 'trial_spec', 'criterion_review', 'early_stop',
        'baseline_fixed_metrics', 'current_fixed_metrics', 'fixed_target_delta',
        'fixed_metric_evidence', 'interpretation', 'observable_trial_assessment', 'physical_prediction_outcome'}
    omitted = set(value) - allowed
    result = {key: copy.deepcopy(item) for key, item in value.items() if key in allowed}
    if isinstance(result.get('criterion_review'), dict):
        result['criterion_review'] = _compact_trial(result['criterion_review'])
    if 'tasks' in value:
        result['task_outcomes'] = [{key: copy.deepcopy(item) for key, item in task.items()
                                  if key not in ('baseline', 'post')} for task in value['tasks']]
    if omitted:
        result['historical_projection'] = {'full_value_sha256': _hash(value),
            'omitted_fields': sorted(omitted), 'raw_source': 'immutable event payload'}
    return result


def _paths(value):
    if isinstance(value, str):
        if value.startswith('/'):
            yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _paths(item)
    elif isinstance(value, list):
        for item in value:
            yield from _paths(item)


class AgentMemory:
    """All identities are scoped to one physical run and explicit method lineage."""
    def __init__(self, root, *, run_root, registry_hash, allowed_parent_registry_hashes=(),
                 engine_version=ENGINE_VERSION):
        self.run_root = Path(run_root).absolute()
        self.root = Path(root).absolute()
        if engine_version not in SUPPORTED_ENGINES:
            raise ValueError('Unsupported memory projection engine')
        self.engine_version = engine_version
        self.storage = self.root / 'engines' / engine_version
        if self.root != self.run_root / 'memory' or self.root.resolve() != self.root:
            raise ValueError('CADRE memory must be a non-symlink run-local memory directory')
        if not isinstance(registry_hash, str) or not registry_hash:
            raise ValueError('Memory requires a method registry hash')
        if any(not isinstance(value, str) or not value for value in allowed_parent_registry_hashes):
            raise ValueError('Explicit parent registry hashes must be nonempty strings')
        self.registry_hash = registry_hash
        self.allowed = {registry_hash, *allowed_parent_registry_hashes}
        self.stats = {'raw_event_reads': 0, 'index_reads': 0, 'new_events_indexed': 0}

    def _safe(self, filename):
        filename = Path(filename).absolute()
        if not filename.is_relative_to(self.run_root) or filename.resolve() != filename:
            raise ValueError('Memory provenance must stay inside this run without symlinks')
        return filename

    @contextmanager
    def _lock(self):
        self.root.mkdir(parents=True, exist_ok=True)
        self._safe(self.root)
        lock = self._safe(self.root / '.lock')
        with lock.open('a') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def _read_event(self, filename):
        data = self._safe(filename).read_bytes()
        self.stats['raw_event_reads'] += 1
        event = json.loads(data)
        if (event.get('schema_version') != 'cadre.feedback_memory.v1'
                or type(event.get('sequence')) is not int or event['sequence'] < 0
                or not isinstance(event.get('event_key'), str)
                or _hash(event.get('payload')) != event.get('payload_sha256')):
            raise ValueError('Immutable memory event is corrupt')
        return event, data

    def _empty(self):
        return {'schema': SCHEMA + '.index', 'engine_version': self.engine_version, 'run_root': str(self.run_root), 'generation': 0,
                'next_sequence': 0, 'events': {}, 'retrievals': {}, 'derived': {}}

    def _save_index(self, index):
        index['generation'] += 1
        _atomic(self.storage / 'index.json', {'index': index, 'sha256': _hash(index)})

    def _load_index(self):
        self._recover_maintenance()
        filename = self._safe(self.storage / 'index.json')
        if not filename.exists():
            index = self._empty()
        else:
            self.stats['index_reads'] += 1
            try:
                envelope = json.loads(filename.read_text())
                index = envelope['index']
                if envelope['sha256'] != _hash(index) or index['schema'] != SCHEMA + '.index' or index['run_root'] != str(self.run_root) or index.get('engine_version') != self.engine_version:
                    raise ValueError('Index identity mismatch')
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError('Memory index is damaged; explicit rebuild_index() is required') from exc
        changed = not filename.exists()
        directory = self._safe(self.root / 'events')
        found = {p.name: p for p in directory.glob('*.json')} if directory.exists() else {}
        missing = set(index['events']) - set(found)
        if missing:
            raise ValueError('Immutable raw memory events are missing: ' + ', '.join(sorted(missing)))
        keys = {entry['event_key'] for entry in index['events'].values()}
        sequences = {entry['sequence'] for entry in index['events'].values()}
        for name, file in sorted(found.items()):
            self._safe(file)
            stat = file.stat()
            if name in index['events']:
                entry = index['events'][name]
                if entry['stat'] != [stat.st_size, stat.st_mtime_ns]:
                    # A harmless metadata change still requires explicit repair;
                    # immutable records do not change during normal operation.
                    raise ValueError('Indexed immutable memory event changed')
                continue
            event, data = self._read_event(file)
            if event['event_key'] in keys or event['sequence'] in sequences:
                raise ValueError('Duplicate memory event key or sequence')
            keys.add(event['event_key']); sequences.add(event['sequence'])
            entry = self._index_event(file, event, data)
            index['events'][name] = entry
            index['next_sequence'] = max(index['next_sequence'], event['sequence'] + 1)
            self.stats['new_events_indexed'] += 1
            changed = True
        if changed:
            self._save_index(index)
        return index

    def _source(self, filename):
        filename = self._safe(filename)
        data = filename.read_bytes()
        return json.loads(data), {'path': str(filename), 'sha256': _sha(data)}

    def _index_event(self, filename, event, data):
        payload = event['payload']
        kind = payload.get('kind')
        if kind not in KINDS or not isinstance(payload.get('case_ids'), list):
            raise ValueError('Memory event requires a supported kind and explicit case IDs')
        case_map, revisions, source_refs = {}, {}, []
        def add_cases(value):
            values = value.values() if isinstance(value, dict) else value or []
            for case in values:
                if isinstance(case, dict) and case.get('case_id'):
                    case_map[case['case_id']] = copy.deepcopy(case)
        def add_revisions(value):
            for revision in value or []:
                if isinstance(revision, dict) and revision.get('case_id'):
                    revisions[revision['case_id']] = revision
        for link in payload.get('chain_links', []):
            add_cases(link.get('diagnoses', []))
        add_cases(payload.get('cases', {})); add_cases(payload.get('observed_cases', {}))
        add_revisions(payload.get('case_revisions', []))
        source = {}
        if payload.get('revision_trace'):
            source, ref = self._source(payload['revision_trace'])
            source_refs.append(ref)
            add_cases(source.get('observed_cases', {}))
            add_revisions(source.get('case_revisions', []))
        for value in (payload.get('report_ref'), *(payload.get('artifact_refs', {}).values())):
            if isinstance(value, dict) and value.get('path') and value.get('sha256'):
                file = self._safe(value['path'])
                if _sha(file.read_bytes()) != value['sha256']:
                    raise ValueError('Memory source artifact hash changed')
                source_refs.append({'path': str(file), 'sha256': value['sha256']})
        match = re.search(r'(?:^|:)(\d+)(?=:|$)', event['event_key'])
        update = payload.get('update', source.get('update', int(match[1]) if match else None))
        cases = [_compact_case(case, revisions.get(case_id)) for case_id, case in sorted(case_map.items())]
        summary = {'schema': SCHEMA + '.summary', 'engine_version': self.engine_version, 'event_id': filename.stem,
                   'event_key': event['event_key'], 'sequence': event['sequence'],
                   'payload_sha256': event['payload_sha256'], 'raw_event': str(filename),
                   'registry_hash': payload.get('registry_hash'), 'source_tasks': payload.get('source_tasks', []),
                   'kind': kind, 'status': payload.get('status'), 'decision': payload.get('decision'),
                   'update': update, 'cases': cases, 'summary': payload.get('summary', source.get('summary')),
                   'source_artifacts': list({ref['path']: ref for ref in source_refs}.values())}
        for key in ('descriptor_hash', 'parent_descriptor_hash', 'current_course', 'trial_id', 'trial_status',
                    'trial_spec', 'admission_status', 'activation_status', 'online_learning_validated',
                    'no_case_findings', 'prior_issue_reviews', 'prior_trial_review_completed'):
            if key in payload or key in source:
                summary[key] = payload.get(key, source.get(key))
        for key in ('trial_review', 'prior_trial_review'):
            if payload.get(key) is not None:
                summary[key] = _compact_trial(payload[key])
        summary = project_summary(summary, engine_version=self.engine_version)
        summary_file = self._safe(self.storage / 'summaries' / (filename.stem + '.json'))
        if summary_file.exists() and json.loads(summary_file.read_text()) != summary:
            raise ValueError('Derived memory summary changed; explicit index repair required')
        if not summary_file.exists():
            _atomic(summary_file, summary)
        stat = filename.stat()
        return {'event_id': filename.stem, 'event_key': event['event_key'], 'sequence': event['sequence'],
                'payload_sha256': event['payload_sha256'], 'file_sha256': _sha(data),
                'stat': [stat.st_size, stat.st_mtime_ns], 'registry_hash': payload.get('registry_hash'),
                'source_tasks': payload.get('source_tasks', []), 'case_ids': payload['case_ids'],
                'kind': kind, 'status': payload.get('status'), 'update': update,
                'has_cases': bool(cases), 'unresolved': not cases or any(c.get('classification') in
                    (None, 'unresolved', 'unknown') for c in cases),
                'summary': str(summary_file), 'summary_sha256': _sha(summary_file.read_bytes()),
                'summary_tokens': reference_token_count(summary),
                'references': sorted(set(_paths(payload)))}

    def record(self, event_key, payload):
        if not isinstance(event_key, str) or not event_key or payload.get('kind') not in KINDS or not isinstance(payload.get('case_ids'), list):
            raise ValueError('Memory events require a key, supported kind and explicit case IDs')
        if payload.get('registry_hash') not in self.allowed:
            raise ValueError('Memory event method is outside explicit same-run compatibility')
        payload = json.loads(_json(payload))
        # Reject bad external provenance before committing an immutable event.
        if payload.get('revision_trace'):
            self._source(payload['revision_trace'])
        for ref in (payload.get('report_ref'), *(payload.get('artifact_refs', {}).values())):
            if isinstance(ref, dict) and ref.get('path') and ref.get('sha256'):
                if _sha(self._safe(ref['path']).read_bytes()) != ref['sha256']:
                    raise ValueError('Memory source artifact hash changed')
        with self._lock():
            index = self._load_index()
            for name, entry in index['events'].items():
                if entry['event_key'] == event_key:
                    existing, data = self._read_event(self.root / 'events' / name)
                    if entry['file_sha256'] != _sha(data) or existing['payload_sha256'] != _hash(payload):
                        raise ValueError('An immutable memory event cannot be overwritten')
                    return existing
            sequence = index['next_sequence']
            event = {'schema_version': 'cadre.feedback_memory.v1', 'sequence': sequence,
                     'event_key': event_key, 'payload_sha256': _hash(payload), 'payload': payload}
            filename = self._safe(self.root / 'events' / f'{sequence:08d}_{_hash(event_key)[:16]}.json')
            if filename.exists():
                raise ValueError('Memory event sequence collision')
            # Event durability precedes index commit. The next operation imports
            # the orphan event if the process stops between these two writes.
            _atomic(filename, event)
            self._load_index()
            return event

    def _verified_summary(self, name, entry):
        raw = self._safe(self.root / 'events' / name).read_bytes()
        self.stats['raw_event_reads'] += 1
        if _sha(raw) != entry['file_sha256']:
            raise ValueError('Selected raw memory event changed')
        filename = self._safe(entry['summary'])
        data = filename.read_bytes()
        if _sha(data) != entry['summary_sha256']:
            raise ValueError('Derived memory summary changed')
        summary = json.loads(data)
        for ref in source_artifact_refs(summary):
            if _sha(self._safe(ref['path']).read_bytes()) != ref['sha256']:
                raise ValueError('Memory source artifact changed')
        return summary

    def related(self, case_ids, *, source_tasks, registry_hash, per_case=3):
        if registry_hash != self.registry_hash or type(per_case) is not int or not 1 <= per_case <= 10:
            raise ValueError('Memory retrieval method or per-case limit is invalid')
        selected, count = [], {case: 0 for case in case_ids}
        with self._lock():
            index = self._load_index()
            for name, entry in sorted(index['events'].items(), key=lambda row: row[1]['sequence'], reverse=True):
                if entry['registry_hash'] not in self.allowed or not set(entry['source_tasks']) <= set(source_tasks) or entry['kind'] == 'observation':
                    continue
                relevant = [case for case in entry['case_ids'] if case in count and count[case] < per_case]
                if not relevant:
                    continue
                event, data = self._read_event(self.root / 'events' / name)
                if _sha(data) != entry['file_sha256']:
                    raise ValueError('Selected raw memory event changed')
                value = event['payload']
                item = {key: value[key] for key in ('kind', 'status') if key in value}
                item['case_ids'] = relevant
                for key in ('chain_links', 'regressions'):
                    if key in value:
                        item[key] = [row for row in value[key] if row.get('case_id') in relevant]
                item['memory_provenance'] = {'event_id': entry['event_id'], 'event_key': entry['event_key'],
                    'payload_sha256': entry['payload_sha256'], 'registry_hash': entry['registry_hash']}
                selected.append(item)
                for case in relevant:
                    count[case] += 1
        return selected

    def retrieve_context(self, task_id, descriptor, *, token_budget=8000, latest_required=True):
        if type(token_budget) is not int or not 1 <= token_budget <= MAX_TOKENS:
            raise ValueError('Memory token budget must be between 1 and 16384')
        with self._lock():
            index = self._load_index()
            candidates = [(name, entry) for name, entry in index['events'].items()
                          if entry['registry_hash'] in self.allowed and task_id in entry['source_tasks']
                          and entry['kind'] in ('proposal', 'completed_feedback')
                          and (entry['has_cases'] or entry['kind'] == 'completed_feedback')]
            candidates.sort(key=lambda row: (row[1]['update'] if row[1]['update'] is not None else -1,
                row[1]['kind'] == 'completed_feedback', row[1]['sequence']), reverse=True)
            completed_updates = [entry['update'] for _, entry in candidates
                                 if entry['kind'] == 'completed_feedback' and entry['update'] is not None]
            if completed_updates:
                # An unfinished newer proposal cannot displace the most recent
                # completed round. Proposals serve as the fallback before any round completes.
                latest_completed = max(completed_updates)
                candidates = [(name, entry) for name, entry in candidates
                              if entry['kind'] == 'completed_feedback' or
                              (entry['update'] is not None and entry['update'] <= latest_completed)]
            rounds, unique = set(), []
            for item in candidates:
                round_key = item[1]['update'] if item[1]['update'] is not None else item[1]['event_id']
                if round_key not in rounds:
                    rounds.add(round_key); unique.append(item)
            context = {'schema': SCHEMA + '.context', 'engine_version': self.engine_version, 'task_id': task_id,
                       'current_descriptor_hash': _hash(descriptor), 'registry_hash': self.registry_hash,
                       'allowed_parent_registry_hashes': sorted(self.allowed - {self.registry_hash}),
                       'entries': [], 'coverage': {'eligible_rounds': len(unique), 'included_rounds': 0,
                       'omitted_rounds': 0, 'omitted_reason': 'older rounds exceed independent memory budget',
                       'latest_round_required': bool(latest_required), 'latest_round_complete': not unique,
                       'excluded_method_events': sum(e['registry_hash'] not in self.allowed for e in index['events'].values()),
                       'summary_policy': ('protected fields exact; all explanatory sentences represented by checked extracts and source references'
                            if self.engine_version == 'semantic_projection_v4' else
                            'all semantic text exact; evidence-reference and historical-static projection declared per entry')},
                       'budget': {'token_budget': token_budget, 'tokens': 0, 'tokenizer': 'o200k_base',
                                  'scope': 'reference text tokens including complete memory context'}}
            def coverage(selection):
                included = {entry['event_id'] for entry in selection['entries']}
                omitted = [entry['event_id'] for _, entry in unique if entry['event_id'] not in included]
                selection['coverage'].update(omitted_event_ids=omitted[:8],
                    omitted_event_ids_sha256=_hash(omitted), omitted_ids_not_listed=max(0, len(omitted)-8))
            coverage(context)
            for position, (name, entry) in enumerate(unique):
                if position and entry.get('summary_tokens', 0) + context['budget']['tokens'] + 64 > token_budget:
                    continue  # Indexed estimate avoids opening unrelated old raw events.
                summary = self._verified_summary(name, entry)
                # An event may cover several tasks. Never send another task's
                # diagnosis as if it belonged to this task.
                original_case_count = len(summary['cases'])
                summary['cases'] = [case for case in summary['cases'] if case.get('task_id') == task_id
                    or (not case.get('task_id') and (len(entry['source_tasks']) == 1 or case['case_id'].startswith(task_id + '/')))]
                if original_case_count and not summary['cases']:
                    raise ValueError('Latest feedback task ownership is ambiguous; cases cannot be silently dropped')
                if not original_case_count and not summary.get('no_case_findings'):
                    raise ValueError('Empty completed memory requires an explicit no_case_findings declaration')
                def with_entry(value):
                    selection = copy.deepcopy(context)
                    selection['entries'].append(value)
                    selection['coverage'].update(included_rounds=len(selection['entries']),
                        omitted_rounds=len(unique)-len(selection['entries']), latest_round_complete=True)
                    coverage(selection)
                    return _seal_context(selection)
                trial = with_entry(summary)
                if trial['budget']['tokens'] > token_budget and position == 0 and latest_required:
                    # The latest round must stay complete; its measured trial-baseline detail moves to the raw event.
                    trial = with_entry(_archive_baseline_detail(summary))
                if trial['budget']['tokens'] > token_budget:
                    if position == 0 and latest_required:
                        raise MemoryBudgetExceeded('Latest completed feedback with every case exceeds independent memory token budget: '
                            + _json({'tokens': trial['budget']['tokens'], 'budget': token_budget,
                                'semantic_texts_clipped': False, 'field_tokens': {key: reference_token_count(value)
                                    for key, value in summary.items() if key in ('cases', 'prior_issue_reviews',
                                    'current_course', 'source_artifacts', 'trial_spec', 'trial_review', 'prior_trial_review')}}))
                    continue
                context = trial
            context['coverage']['omitted_rounds'] = len(unique)-len(context['entries'])
            coverage(context)
            context = _seal_context(context)
            validate_context(context, token_budget=token_budget)
            identity = context['identity']
            if identity not in index['retrievals']:
                filename = self._safe(self.storage / 'retrievals' / (identity + '.json'))
                _atomic(filename, context)
                index['retrievals'][identity] = {'path': str(filename), 'sha256': _sha(filename.read_bytes()),
                    'task_id': task_id, 'event_ids': [entry['event_id'] for entry in context['entries']],
                    'max_sequence': max((entry['sequence'] for entry in context['entries']), default=-1),
                    'archived': False}
                self._save_index(index)
            else:
                stored = index['retrievals'][identity]
                if _sha(self._safe(stored['path']).read_bytes()) != stored['sha256']:
                    raise ValueError('Frozen memory retrieval changed')
            return context

    def rebuild_index(self):
        """Explicit recovery; preserve damaged bytes and unknown derived files."""
        with self._lock():
            self._recover_maintenance()
            filename = self._safe(self.storage / 'index.json')
            if filename.exists():
                data = filename.read_bytes()
                target = self._safe(self.storage / 'archive' / 'indexes' / (_sha(data) + '.json'))
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    target.write_bytes(data)
                filename.unlink()
            # Rebuild only accelerators. Unknown prior cache/retrieval ownership
            # cannot be reconstructed safely and is deliberately not assumed.
            return self._load_index()['generation']

    def cache_derived(self, value, *, source_event_ids, published=False,
                      ttl_seconds=86400, lease_until=None, now=None):
        """Create an owned cache; published or leased caches are not collectible.

        Callers must publish or lease a cache before exposing its path outside
        this module. Expiry starts quarantine; a separate grace period precedes
        deletion. Neither operation applies to raw events or evidence.
        """
        now = time.time() if now is None else float(now)
        if not isinstance(ttl_seconds, (int, float)) or ttl_seconds < 0:
            raise ValueError('Derived cache TTL must be nonnegative')
        if lease_until is not None and not isinstance(lease_until, (int, float)):
            raise ValueError('Derived cache lease must be an absolute timestamp')
        with self._lock():
            index = self._load_index()
            known = {entry['event_id']: entry for entry in index['events'].values()}
            if not source_event_ids or any(event_id not in known for event_id in source_event_ids):
                raise ValueError('Derived cache needs existing immutable source events')
            sources = {event_id: known[event_id]['payload_sha256'] for event_id in sorted(set(source_event_ids))}
            identity = _hash({'value': value, 'sources': sources})
            filename = self._safe(self.storage / 'derived' / (identity + '.json'))
            if identity not in index['derived'] or index['derived'][identity]['removed']:
                _atomic(filename, value)
                index['derived'][identity] = {'path': str(filename), 'sha256': _sha(filename.read_bytes()),
                    'original_path': str(filename),
                    'source_events': sources, 'published': bool(published), 'removed': False,
                    'kind': 'engine_generation_cache', 'created_at': now,
                    'expires_at': now + ttl_seconds, 'lease_until': lease_until,
                    'quarantined_at': None}
                self._save_index(index)
            else:
                item = index['derived'][identity]
                if _sha(self._safe(item['path']).read_bytes()) != item['sha256']:
                    raise ValueError('Existing derived cache changed')
                changed = False
                if published and not item['published']:
                    item['published'] = True; changed = True
                if lease_until is not None and lease_until > (item['lease_until'] or 0):
                    item['lease_until'] = lease_until; changed = True
                if changed:
                    self._save_index(index)
            return copy.deepcopy(index['derived'][identity])

    def _recover_maintenance(self):
        """Finish a durable maintenance intent before accepting another query."""
        journal_file = self._safe(self.storage / '.maintenance_pending.json')
        if not journal_file.exists():
            return
        envelope = json.loads(journal_file.read_text())
        journal = envelope['journal']
        if envelope['sha256'] != _hash(journal) or journal['schema'] != SCHEMA + '.maintenance_intent':
            raise ValueError('Memory maintenance intent is damaged; explicit recovery required')
        index_file = self._safe(self.storage / 'index.json')
        current = json.loads(index_file.read_text())
        if (current['sha256'] != _hash(current['index']) or current['sha256'] not in
                (journal['before_sha256'], _hash(journal['after_index']))):
            raise ValueError('Memory maintenance intent does not match the durable index')
        for action in journal['receipt']['actions']:
            operation = action['action']
            if operation not in ('archive', 'quarantine', 'delete'):
                continue
            source = self._safe(action['path'])
            if source.exists() and _sha(source.read_bytes()) != action['sha256']:
                raise ValueError('Memory maintenance source hash changed')
            if operation in ('archive', 'quarantine'):
                target = self._safe(action['destination'])
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    if _sha(target.read_bytes()) != action['sha256']:
                        raise ValueError('Memory maintenance destination hash changed')
                    if source.exists():
                        source.unlink()
                elif source.exists():
                    os.replace(source, target)
                else:
                    raise ValueError('Memory maintenance source and destination are missing')
                self._sync_directory(target.parent)
            elif source.exists():
                # The journal can only be emitted by maintain(), after expiry,
                # quarantine, grace, references, lease, source and hash checks.
                if source.parent != self.storage / 'quarantine':
                    raise ValueError('Memory collection is restricted to owned quarantine files')
                source.unlink()
            self._sync_directory(source.parent)
        final_index = journal['after_index']
        _atomic(index_file, {'index': final_index, 'sha256': _hash(final_index)})
        receipt = journal['receipt']
        _atomic(self._safe(self.storage / 'maintenance' / (receipt['identity'] + '.json')), receipt)
        journal_file.unlink()
        self._sync_directory(self.storage)

    @staticmethod
    def _sync_directory(directory):
        descriptor = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def maintain(self, *, pinned_event_ids=(), pinned_paths=(), now=None,
                 quarantine_grace_seconds=86400):
        """Archive obsolete summaries; quarantine then collect expired owned caches."""
        now = time.time() if now is None else float(now)
        if not isinstance(quarantine_grace_seconds, (int, float)) or quarantine_grace_seconds < 0:
            raise ValueError('Quarantine grace period must be nonnegative')
        with self._lock():
            index = self._load_index()
            before_hash = _hash(index)
            start_generation = index['generation']
            events = {entry['event_id']: entry for entry in index['events'].values()}
            references = {str(Path(value).absolute()) for value in pinned_paths}
            for entry in events.values():
                references.update(entry['references'])
            pinned = set(pinned_event_ids)
            actions, changed = [], False
            known = {item['path'] for item in index['derived'].values()} | {item['path'] for item in index['retrievals'].values()}
            def note(action, filename, reason, *, data=None, destination=None):
                filename = self._safe(filename)
                if data is None and filename.is_file():
                    data = filename.read_bytes()
                item = {'action': action, 'path': str(filename), 'reason': reason,
                        'sha256': _sha(data) if data is not None else None,
                        'bytes': len(data) if data is not None else 0}
                if destination is not None:
                    item['destination'] = str(destination)
                actions.append(item)
            newest = {}
            for identity, item in index['retrievals'].items():
                current = newest.get(item['task_id'])
                if current is None or item['max_sequence'] > index['retrievals'][current]['max_sequence']:
                    newest[item['task_id']] = identity
            for identity, item in index['retrievals'].items():
                filename = self._safe(item['path'])
                data = filename.read_bytes()
                if _sha(data) != item['sha256']:
                    note('retain', filename, 'hash_changed', data=data); continue
                if item['archived']:
                    continue
                if str(filename) in references or pinned.intersection(item['event_ids']):
                    note('retain', filename, 'pinned_or_referenced', data=data); continue
                if identity == newest[item['task_id']]:
                    note('retain', filename, 'latest_task_retrieval', data=data); continue
                if any(events.get(event_id, {}).get('unresolved', True) for event_id in item['event_ids']):
                    note('retain', filename, 'unresolved_source', data=data); continue
                target = self._safe(self.storage / 'archive' / 'retrievals' / filename.name)
                note('archive', filename, 'superseded_derived_retrieval', data=data, destination=target)
                item.update(path=str(target), archived=True); changed = True
            for item in index['derived'].values():
                if item['removed']:
                    continue
                filename = self._safe(item['path'])
                if not filename.exists():
                    note('retain', filename, 'registered_cache_missing'); continue
                data = filename.read_bytes()
                sources = item['source_events']
                if item['sha256'] != _sha(data):
                    reason = 'hash_changed'
                elif item['published'] or {str(filename), item.get('original_path')} & references or pinned.intersection(sources):
                    reason = 'pinned_published_or_referenced'
                elif item.get('lease_until') is not None and item['lease_until'] > now:
                    reason = 'active_lease'
                elif any(event_id not in events or events[event_id]['payload_sha256'] != digest for event_id, digest in sources.items()):
                    reason = 'unknown_source'
                elif any(events[event_id]['unresolved'] or events[event_id]['kind'] != 'completed_feedback' for event_id in sources):
                    reason = 'unresolved_or_uncompleted_source'
                elif item.get('expires_at') is None:
                    reason = 'unknown_expiry'
                elif now < item['expires_at']:
                    reason = 'not_expired'
                elif item.get('quarantined_at') is None:
                    target = self._safe(self.storage / 'quarantine' / filename.name)
                    note('quarantine', filename, 'expired_owned_unpublished_unreferenced_cache', data=data, destination=target)
                    item.update(path=str(target), quarantined_at=now); changed = True
                    continue
                elif now < item['quarantined_at'] + quarantine_grace_seconds:
                    reason = 'quarantine_grace_period'
                else:
                    note('delete', filename, 'expired_quarantined_unleased_unreferenced_derived_cache', data=data)
                    item['removed'] = True; changed = True
                    continue
                note('retain', filename, reason, data=data)
            # No run scan: raw evidence/checkpoints are outside our authority.
            for directory in ('derived', 'tmp', 'retrievals', 'quarantine'):
                base = self._safe(self.storage / directory)
                if base.exists():
                    for filename in sorted(base.iterdir()):
                        if str(filename) not in known:
                            if filename.is_symlink():
                                actions.append({'action': 'retain', 'path': str(filename), 'reason': 'unknown_symlink', 'sha256': None, 'bytes': 0})
                            else:
                                note('retain', filename, 'unknown_unregistered_artifact')
            if changed:
                index['generation'] += 1
            receipt = {'schema': SCHEMA + '.maintenance', 'index_generation_before': start_generation,
                       'index_generation_after': index['generation'], 'actions': actions,
                       'protected': {'raw_events': len(index['events']), 'evidence': 'outside maintenance scope',
                                     'summaries': 'retained as indexed provenance'},
                       'quarantine_grace_seconds': quarantine_grace_seconds,
                       'reclaimed_bytes': sum(item['bytes'] for item in actions if item['action'] == 'delete')}
            receipt['identity'] = _hash(receipt)
            if changed:
                journal = {'schema': SCHEMA + '.maintenance_intent', 'before_sha256': before_hash,
                           'after_index': index, 'receipt': receipt}
                _atomic(self._safe(self.storage / '.maintenance_pending.json'), {'journal': journal, 'sha256': _hash(journal)})
                self._recover_maintenance()
            else:
                target = self._safe(self.storage / 'maintenance' / (receipt['identity'] + '.json'))
                if not target.exists():
                    _atomic(target, receipt)
            return receipt
