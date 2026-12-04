# Stage Rules

Rules for this stage. Cross-stage rules are in [AGENT_RULES.md](../../../AGENT_RULES.md).

| ID | Requirement |
| --- | --- |
| M02 | Deduplicate retrieval, then archive. Collect only declared derived data/caches with no protected references, pins or leases; raw responses, evidence, unknown files and unresolved trials are protected. |
| M03 | Maintain under the writer lock, with action/skip/hash/byte receipts. Feedback Agents cannot delete evidence against their proposals. |
