---
name: runtime-repair
description: Diagnose experiment runtime failures and propose bounded infrastructure repairs or retries for independent validation and versioned recovery. Covers simulation, evaluation, feedback and trial orchestration; excludes reward tuning and normal failed-learning outcomes.
---

# Repair Experiment Infrastructure

Follow the [agent rules](../../AGENT_RULES.md) and the [stage rules](references/rules.md). Use the supplied profile and native schema.

## Inputs

Lifecycle incident or typed feedback route, request/method hashes, bounded traceback and prior attempts, allowed source, durable checkpoint and paired reward, counters, pending trial/deadline, recovery state, active STOP and independent checks.

## Procedure

1. Identify the failed stage and verify the pinned method, checkpoint and pending work. Separate implementation defects, transient resource/provider failures and integrity failures. Handled invalid proposals and weak learning remain in their own loops; do not interrupt a healthy learner.
2. Identify a reproducible cause. For repeated schema rejection, compare the producer's supplied interface, the rejected payload and the consumer's requirements before declaring regeneration exhausted; contradictory or incomplete generation contracts are infrastructure defects. Propose the smallest allowed patch or bounded retry, preserving original evidence.
3. Submit patches in a separate source copy with a reproducing regression, unchanged checks and protected-control validation (F16). Do not remove validators or alter reward, learning or evaluation controls to make a candidate pass.
4. Let the executor validate and freeze the new method and resume as F16 specifies. Startup recovery may use fresh weights only when no checkpoint exists.
5. Report completion only from actual recovery receipts; a launched process is not a completed recovery.

## Handoff

Return native cause, retry/patch proposal, exact allowed changes, regression expectation and limitations.
