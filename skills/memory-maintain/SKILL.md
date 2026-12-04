---
name: memory-maintain
description: Record and maintain run-local derived RL memory under the frozen archive and cache policy. Preserve raw evidence and unresolved experience; use for maintenance rather than prompt compression or general filesystem cleanup.
---

# Maintain Feedback Memory

Follow the [agent rules](../../AGENT_RULES.md) and the [stage rules](references/rules.md). Use the supplied profile and native schema.

## Inputs

Immutable event store, completed diagnosis/trial receipts, configured index and namespace, registered derived objects and rebuild recipes, hashes, references, pins, leases and pending trials.

## Procedure

1. Preserve source-linked records, including keeps, negative and inconclusive results (M01, M08).
2. Keep failed-attempt experience and cumulative compute when learning state is restored. Distinguish repeated checkpoint numbers by attempt/branch and origin.
3. Deduplicate only proven duplicates of eligible derived objects (M02). Similar text does not make independent experiments duplicates. Append corrections/supersession links rather than rewriting source events.
4. Perform permitted maintenance under the writer lock and independent reference/pin/lease checks (M03). Unknown provenance requires classification, not deletion.
5. Preserve captured raw successes (F20). Video scheduling and optional HTML generation remain separate from required memory publication.
6. Review action/skip receipts, hashes, locators and reclaimed bytes. Zero reclamation is valid.

## Handoff

Return native maintenance results and receipt references, including protected/skipped objects and unresolved integrity problems. This stage grants no general cleanup authority.
