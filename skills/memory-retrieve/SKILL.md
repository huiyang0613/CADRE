---
name: memory-retrieve
description: Prepare bounded, traceable run-local experience for an RL feedback call, including the latest compatible diagnosis. Use before diagnosis or revision; this is retrieval guidance, not an additional mandatory model call or deletion policy.
---

# Retrieve Feedback Memory

Follow the [agent rules](../../AGENT_RULES.md) and the [stage rules](references/rules.md). Use the supplied profile and native schema.

## Inputs

Run/task/method/course/reset identities, evidence cutoff, explicit lineage, compatible index, required previous diagnosis, unresolved trials and original criteria, source hashes, memory and complete-request allocations.

## Procedure

1. Select compatible indexed records, including the latest completed compatible diagnosis and keeps (M05, M06). An empty fresh history differs from a missing required record.
2. Verify identities and hashes before projection. Preserve hypotheses, alternatives, physical predictions, measured outcomes, uncertainty and original trial criteria; separate failed execution from a negative learning result.
3. Apply only the configured projection (M07); it does not permit arbitrary paraphrasing or clipping.
4. Count the projection and additional memory reads within the memory and whole-request budgets (M04). Freeze selected IDs, hashes, coverage, omissions and token counts.
5. Deliver required experience in the initial packet. L4 receives its separate implementation-free projection.

## Handoff

Return the native prior-feedback payload and delivery/source receipts, or the typed integrity/capacity failure. Explain omissions and how originals remain retrievable. Retrieval cannot increase budgets, delete evidence or start training.
