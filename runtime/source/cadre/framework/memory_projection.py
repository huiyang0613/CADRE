"""Checked, extractive explanatory-memory compression for projection v4.

Case evidence, hypotheses, alternatives, predictions, measured outcomes and trial
criteria are protected fields. Only explanatory summaries and revision reasons
may be shortened. Source records remain immutable; this module never writes them.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re

VERSION = 'semantic_projection_v4'
POLICY = 'checked_explanatory_extracts_v1'

# Conservative sentence boundaries: decimals, abbreviations and unpunctuated
# blocks stay together. A long indivisible passage is never character-truncated.
_BOUNDARY = re.compile(r'(?<=[.!?])\s+(?=[A-Z])|\n\s*\n')


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
        allow_nan=False).encode()).hexdigest()


def _sentences(text):
    return [part.strip() for part in _BOUNDARY.split(text) if part.strip()]


def _eligible(summary):
    # Unknown fields default to protected. A trial's reason or original criterion
    # is not interchangeable with a revision's explanatory rationale.
    if isinstance(summary.get('summary'), str):
        yield ('summary',)
    for i, case in enumerate(summary.get('cases', [])):
        revision = case.get('revision')
        if isinstance(revision, dict) and isinstance(revision.get('reason'), str):
            yield ('cases', i, 'revision', 'reason')


def _get(value, path):
    for key in path:
        value = value[key]
    return value


def _set(value, path, text):
    parent = value
    for key in path[:-1]:
        parent = parent[key]
    parent[path[-1]] = text


def _witnesses(summary, path):
    """Only fields retained verbatim by the isolated L4 history adapter qualify."""
    found = {}
    # Task filtering occurs after index projection. Never let one task/case's
    # explanation depend on another case that a later retrieval may exclude.
    if path[0] != 'cases':
        return found
    for i, case in enumerate(summary.get('cases', [])):
        if i != path[1]:
            continue
        for field in ('physical_observation', 'hypothesis', 'alternative_causes', 'expected_online_effect'):
            if isinstance(case.get(field), str):
                for sentence in _sentences(case[field]):
                    found.setdefault(sentence, ('cases', i, field))
        for field in ('phase_expectation', 'native_expectation', 'falsification'):
            revision = case.get('revision') or {}
            if isinstance(revision.get(field), str):
                for sentence in _sentences(revision[field]):
                    found.setdefault(sentence, ('cases', i, 'revision', field))
    return found


def _selection(parts, witnesses):
    """Keep every unique statement; only exact represented repetitions are elided."""
    anchors = {0, len(parts)-1}
    seen, selected = set(), []
    for i, sentence in enumerate(parts):
        if sentence not in seen and (i in anchors or sentence not in witnesses):
            seen.add(sentence)
            selected.append(i)
    return selected


def compact_explanations(summary, token_count):
    """Project an existing structural summary and independently verify coverage.

    This does not claim every historical explanatory sentence enters the prompt.
    It does guarantee that all non-eligible fields are identical and all selected
    strings are complete source sentences. Every original sentence is represented
    exactly once or more in retained text or protected semantic fields. Unique
    explanations are never dropped using keyword heuristics or model judgment.
    """
    original = copy.deepcopy(summary)
    result = copy.deepcopy(summary)
    edits = []
    for path in _eligible(original):
        witnesses = _witnesses(original, path)
        text = _get(original, path)
        if token_count(text) < 256:
            continue
        parts = _sentences(text)
        selected = _selection(parts, witnesses)
        compact = ' '.join(parts[i] for i in selected)
        if compact == text or len(selected) == len(parts):
            continue
        retained_texts = {parts[i] for i in selected}
        represented_fields = sorted({witnesses[s] for s in parts if s not in retained_texts})
        receipt = {'path': list(path), 'source_sha256': _hash(text),
            'source_sentences': len(parts), 'retained_sentence_ids': selected,
            'archived_sentences': len(parts)-len(selected),
            'retained_sha256': _hash(compact),
            'represented_fields': [list(field) for field in represented_fields]}
        # The receipt is part of the request. Do not "compress" by transferring
        # more tokens from text into bookkeeping.
        if token_count(compact) + token_count(receipt) + 32 >= token_count(text):
            continue
        _set(result, path, compact)
        edits.append(receipt)
    result['engine_version'] = VERSION
    result['projection']['version'] = VERSION
    result['projection']['semantic_texts'] = 'protected fields exact; checked explanatory extracts'
    result['projection']['semantic_compaction'] = {
        'policy': POLICY, 'source': 'raw_event payload and hashed source_artifacts',
        'protected_fields': 'all fields except explicitly listed explanatory extracts',
        'sentence_coverage': 'every source sentence retained here or in named protected fields; exact duplicates represented once',
        'archived_explanation_available': True, 'paraphrases': False, 'excerpts': edits}
    validate_projection(original, result)
    return result


def validate_projection(original, projected):
    """Check immutable field coverage and each extract without trusting its receipt."""
    projection = projected.get('projection', {})
    coverage = projection.get('semantic_compaction', {})
    if (projected.get('engine_version') != VERSION or projection.get('version') != VERSION
            or coverage.get('policy') != POLICY or coverage.get('paraphrases') is not False
            or not isinstance(coverage.get('excerpts'), list)):
        raise ValueError('Invalid checked memory projection')
    allowed = set(_eligible(original))
    restored = copy.deepcopy(projected)
    seen_paths = set()
    for receipt in coverage['excerpts']:
        path = tuple(receipt.get('path', []))
        if path not in allowed or path in seen_paths:
            raise ValueError('Memory extract changes a protected or duplicate field')
        seen_paths.add(path)
        witnesses = _witnesses(original, path)
        source = _get(original, path)
        parts = _sentences(source)
        selected = receipt.get('retained_sentence_ids')
        if (not isinstance(selected, list) or any(type(i) is not int for i in selected)
                or selected != sorted(set(selected)) or any(not 0 <= i < len(parts) for i in selected)):
            raise ValueError('Memory extract has invalid sentence coverage')
        retained = ' '.join(parts[i] for i in selected)
        retained_texts = {parts[i] for i in selected}
        if not set(parts) <= retained_texts | set(witnesses):
            raise ValueError('Memory extract lost a unique source sentence')
        represented_fields = sorted({witnesses[s] for s in parts if s not in retained_texts})
        if (_get(projected, path) != retained or receipt.get('source_sha256') != _hash(source)
                or receipt.get('retained_sha256') != _hash(retained)
                or receipt.get('source_sentences') != len(parts)
                or receipt.get('archived_sentences') != len(parts)-len(selected)
                or receipt.get('represented_fields') != [list(field) for field in represented_fields]):
            raise ValueError('Memory extract content or source coverage changed')
        _set(restored, path, source)
    restored['engine_version'] = original.get('engine_version')
    restored['projection'] = copy.deepcopy(original.get('projection'))
    if restored != original:
        raise ValueError('Memory projection changed protected facts, criteria or provenance')
    return projected
