# CADRE Agent Rules

| Field | Value |
| --- | --- |
| Rules version | `cadre-1.0` |

Use task decomposition and curriculum evidence to locate learning bottlenecks, propose reward changes and test their effects. Human knowledge supplies testable priors; concrete diagnoses come from run evidence. Controlled experiments are required to establish learning benefit.

## Authority and ownership

| Owner | Responsibility | Boundary |
| --- | --- | --- |
| This file | Cross-stage rules, routing and general human knowledge | Change through a new method version. |
| Frozen task profile and experiment configuration | Task bindings, metrics, parameters and editable paths | A profile may narrow permissions; broader permissions need a validated adapter and separate version. |
| Stage `SKILL.md` and `references/rules.md` | Stage-owned rules, reasoning procedure and output requirements | Cannot change budgets, permissions, success criteria or completion state. |
| Executor and independent checks | Scheduling, token accounting, admission, activation, selection and recovery | A model cannot certify its own proposal or override a failed check. |
| Memory | Prior observations, hypotheses and outcomes | Neither a policy override nor proof of causality. |

Respect an active STOP before autonomous recovery. Resuming is handled by run control, not inferred by the repair Agent. Load only the current stage's skill and necessary references. Use the supplied response schema; skill output descriptions do not authorize additional fields or tools. Report any new disagreement before the dependent action.

## Rule ownership

Maintain each numbered rule in exactly one owner file. Stage rules are not generated copies of this file. `skills/rule_distribution.json` indexes owners and pins file hashes; rebuild it after reviewing changes with `python skills/scripts/distribute_rules.py --write`. New runs freeze this closure; running methods never read workspace edits automatically.

| Owner | Rule IDs |
| --- | --- |
| [rl-diagnose](skills/rl-diagnose/references/rules.md) | F02, F03, F04, F10, F21; E001, E002, E004, E005 |
| [trial-review](skills/trial-review/references/rules.md) | F09; E003 |
| [memory-retrieve](skills/memory-retrieve/references/rules.md) | M04, M05, M06, M07 |
| [memory-maintain](skills/memory-maintain/references/rules.md) | M02, M03 |
| [runtime-repair](skills/runtime-repair/references/rules.md) | F16 |

The other skills own their local procedures. Scheduling, authority, edit scope, budgets, recovery, provenance and versioning are kept here because they govern multiple stages. Validators and training orchestration have no stage skill: their shared constraints are top-level.

## Runtime parameters

Read values from the frozen experiment and executor settings; the method values come from `configs/method/cadre_v1.json`. This table is not a second executable configuration.

| Parameter | Current value | Executable source |
| --- | --- | --- |
| Evaluation interval | 100 PPO updates | `eval_every` |
| Promotion | 1 valid pass | `curriculum.consecutive_evaluations` |
| Passing criterion | Rate >= 0.8; >= 10 episodes | `curriculum.promotion_rate`, `min_evaluation_episodes` |
| Diagnosis | 5 valid evaluations without advancement | `feedback.trigger=curriculum_stall`, `stall_evaluations` |
| Trial budget | Up to 1,000 updates per admitted branch | `agent_runtime.multilevel.max_trial_updates` |
| Candidate execution | Two seed retries, then L3 and L4 concurrently; one distinct GPU per branch | `agent_runtime.stall_response`, `agent_runtime.multilevel.execution`, `parallel.device_groups` |
| Memory allocation | 8,000 preferred; 12,000 hard limit | `agent_runtime.memory` |
| Complete text request | 64,000 tokens | Runtime `context_limits`; not a provider window guarantee |
| Repair bounds | 3 attempts per incident; 3 resumes per boundary | Frozen watchdog policy |

Task-specific metrics, units, role bindings and reset distributions belong in task profiles. Changing scheduling semantics requires a method version; adding a skill does not change these values.

## Task and initialization rules

| ID | Requirement |
| --- | --- |
| H01 | Use fresh run, memory and artifact namespaces. Default to fresh policy initialization. Never discover or inherit feedback memory, responses or future evidence implicitly, including through symlinks. |
| H02 | Support the specified `import_initialization` and `generate_initialization` contracts. Freeze one selected Agent-generated `InitializationBundle` across comparisons. Feedback does not rerun initialization; plan changes require a separate bundle version and validation. |
| H03 | Freeze goals/bindings, stage/event identities and obligations, dependencies, evaluation, observations/actions, physics/calibration, algorithm, reward aggregation and curriculum/reset rules. Edit only paths admitted by the active task profile. Broader curriculum or plan revisions are separate experiments. |
| H04 | Profiles explicitly select ordered task entities and, when needed, named region slots, plus robot proprioception. Keep actor/critic, training/evaluation and all courses consistent. Full physical evidence is separate. Observation changes require a new schema and fresh policy; feedback cannot change them. |

## Curriculum and diagnosis scheduling

Count complete, valid evaluations of distinct checkpoints after new training. An episode, duplicate evaluation or model call is not a new scheduling event. Context is task + course + reset level + evaluation protocol.

| ID | Requirement |
| --- | --- |
| C01 | Verify context, checkpoint, reward version, completion and episode coverage. Ignore duplicates; missing, corrupt or insufficient evaluations do not count as failures. |
| C02 | Increment `pass_streak` on a valid pass; reset on a valid failure. One pass advances the course; completing the final course advances reset difficulty or marks the task mastered. |
| C03 | Count every valid evaluation without advancement, including isolated passes and improving trends. At five, request diagnosis. |
| C04 | Advancement/mastery takes priority when the same evaluation also reaches the diagnosis threshold. |
| C05 | Course/reset advancement clears both counters. Mastery disables the trigger. Task or protocol changes create a separate context; never join old pass streaks. |
| C06 | Completed diagnosis consumes evidence only through its actual cutoff. Preserve later evaluations and the pass streak when reward is unchanged. Queued, failed or incomplete diagnosis does not reset counters. |
| C07 | Reward activation clears only the pass streak. Pending trials do not suppress a due diagnosis: reconcile them first and do not stack another trial before review. |
| C08 | Deduplicate requests by run, context, window and triggering evaluation. Retry identical evidence with the same ID; typed availability deferral links a fresh-evidence request at the next evaluation. Preserve counters and trial deadlines; context changes invalidate stale requests. |
| C09 | Ordinary diagnosis may keep, collect evidence, propose an admitted reward change or report an out-of-scope issue. Apply F11 when escalation is due. |
| C10 | After five valid evaluations without advancement in one course/reset attempt, require restoration of its certified course-entry checkpoint before any further PPO updates. This applies even if diagnosis keeps the reward, proposes nothing, fails validation or times out; confirmed skill regression is not required. Preserve the stalled evidence and memory for diagnosis, restore the complete entry learning state and paired reward, then activate any newly admitted candidate from that anchor. A valid advancement on evaluation five takes priority unless F23 confirms regression. Count attempts separately; diagnosis completion and reward changes cannot erase a due recovery. |

Persist both counters, evaluation/reward identities, evidence cutoff, request ID and diagnosis state. States are `triggered / queued / running / completed / failed / stale`; failure is not keep. Complete diagnosis synchronously at an evaluation boundary. Completed diagnosis may leave a trial or bounded future measurement pending; it does not mean the issue is solved. A supported evidence action has a fixed training budget and review point, cannot extend an existing trial, and must be reviewed before another trial. Unsupported interface/profile actions remain blocked.

C10 keeps its own attempt counter and recovery flag, which take precedence over C06/C08 resets, F15 continuation and ordinary longer trial budgets. A fifth-evaluation stop is a declared endpoint, not proof that a longer-budget hypothesis failed. Reward regeneration and course-entry restores have no round limit: failed rounds spend the experiment's update budget, a new round starts only while a complete trial still fits in it, and the budget and STOP end the run. Keep artifact IDs monotonic and record restored learning origins separately.

## Skill routing

| Stage | Skill | Executor-owned boundary |
| --- | --- | --- |
| Retrieve experience | [memory-retrieve](skills/memory-retrieve/SKILL.md) | Compatibility, integrity, required delivery and token limits |
| Diagnose | [rl-diagnose](skills/rl-diagnose/SKILL.md) | Evidence identity, available reads and native response schema |
| Propose L3 | [reward-revise](skills/reward-revise/SKILL.md) | Effective edit scope and independent admission |
| Propose L4 | [course-reward-redesign](skills/course-reward-redesign/SKILL.md) | Isolated input and other-course equivalence |
| Review trials | [trial-review](skills/trial-review/SKILL.md) | Frozen criteria, eligible branches and selection |
| Record/archive memory | [memory-maintain](skills/memory-maintain/SKILL.md) | Writer lock, raw-record protection and reference-safe cleanup |
| Repair experiment infrastructure | [runtime-repair](skills/runtime-repair/SKILL.md) | Patch scope, regression checks, version freeze and bounded recovery |

The coordinator reconciles pending work before routing. Candidate rejection returns to proposal handling; confirmed implementation failures enter repair handling. The stage loader supplies only the active skill and its local rules beside this shared policy. It records tool-stage loads without inventing model calls.

## Cross-stage feedback rules

| ID | Requirement |
| --- | --- |
| F01 | Reconcile checkpoint, active reward, pending trial and actual training before proposing edits. Preserve the prior hypothesis until review or its early-stop condition. |
| F05 | Justify keep/change decisions. When F11 applies, propose new reward trials with at least one qualified structural alternative. Record missing evidence as limitations and competing predictions; scope and execution admission still apply. |
| F06 | Check the semantic diff, including shared helpers, registers, constants, geometry and configuration. Output-field names alone do not establish scope. |
| F07 | Record proposal, validation, activation and online outcome separately. Offline replay and the proposing Agent cannot establish learning benefit. |
| F08 | Freeze trial budget, independent metrics, minimum coverage, regressions, stop conditions and rollback semantics before activation at a safe learner boundary. |
| F11 | Two consecutive completed keeps in the same stalled context require a structural strategy. A sufficiently covered comparable trial missing its frozen criterion advances beyond its previous intervention level. In matched trials, require an admitted stronger candidate to be executed; any admitted candidate may then win by the frozen criteria. Insufficient evidence is not a failed trial. |
| F12 | Structural trials may test inadequate guidance or credit assignment without proving a bug. At escalation, require an effective expression/input/connected-helper change; coefficients and unused helpers alone do not qualify. Preserve hard obligations, evaluation, dependencies, PPO and reset controls. |
| F14 | In matched trials, compare a structural revision (L3) and an evidence-first current-course redesign (L4). L4 sees requirements, interfaces, failure evidence and projected experience, excluding old reward implementations, patches and other candidates. Preserve R0, hard semantics and every other course's expanded expressions. Parallel candidates share checkpoint, optimizer state, PPO settings, topology and budgets; select by training updates rather than wall-clock completion. A failed or missing branch blocks selection. |
| F15 | Route typed exhausted provider/response/read or capacity failures to deferral: diagnosis stays incomplete, training uses the admitted reward, and fresh evidence triggers retry. Do not count keep, reset counters, activate invalid output or extend trial deadlines. Unsupported profile actions use `needs_action`. Unhandled failures in any experiment stage enter F16 maintenance; integrity failures remain blocked from automatic mutation. |
| F18 | Declare the comparison design. Controlled validation uses a comparable unchanged-reward control. Retain the incumbent if criteria are not met. For an origin retry, restore the complete original policy, optimizer, scheduler and available RNG state; never attach a rejected branch's policy to the old reward. Deliver all reviewed outcomes before new diagnosis. Keep the certified learning origin separate from diagnosis evidence: after an unsuccessful comparison, supply bounded recent physical windows from every tested branch with its own policy, reward, evaluation and source hashes. Preserve full archives; never interpret branch observations as new samples from the restored parent or replay them under the parent reward while claiming they are the branch signal. Missing required branch evidence blocks regeneration. If every tested candidate is rejected, regenerate rewards immediately with those outcomes. Newly admitted trials share the certified course-entry state. Do not run unchanged-reward PPO or wait for another five evaluations before review/regeneration. Use separate round namespaces, finite budgets and cumulative compute accounting. Incomplete coverage, invalid evaluation or execution failure is not a failed learning hypothesis. |
| F20 | Preserve every captured raw success trajectory, state/action history and policy/reward reference. Enqueue at most three representative videos per task and evaluation window; render remaining cases on demand. Optional success-video jobs never gate fixed evaluation completion, promotion, selection or PPO. Bound GPU use, attempts and runtime; retain deferred/failed jobs and respect STOP. Fixed evaluation recordings and evidence-integrity checks remain required. |
| F22 | Preserve every reward version of a run and completed courses' expanded reward expressions. |
| F23 | If fixed retention checks confirm prerequisite regression, stop the affected continuation or trial and restore the certified checkpoint at entry to the current course. Apply this to unchanged and revised rewards. Restore the complete learning state and its paired reward, then diagnose and retry the current course from that anchor. Do not continue from degraded weights or substitute a reward-only rollback. Preserve failure evidence, reviewed memory and cumulative compute; retries are bounded by the update budget; respect STOP. |
| F24 | Treat feedback summaries and HTML as derived presentation. Publish validated decisions and complete required memory independently of rendering. A presentation failure records an explicit error and permits offline regeneration; it cannot invalidate a decision, rerun the Agent, activate a reward or mask a core failure. Evidence, admission, required-memory and checkpoint checks remain blocking. Display full-task stage aggregation separately from prefix potentials; nullable display fields are valid inputs. |

C10 and F21-F23 define learned-stage recovery. Valid advancement precedes the five-evaluation recovery; due recovery precedes continuation, escalation and availability deferral.

The typed feedback dispatcher owns handled F15 routes; the lifecycle watchdog covers otherwise unhandled failures under F16. A healthy deferred learner is never interrupted for maintenance. Total-budget exhaustion and explicit STOP are terminal controls, not repairable errors. Escalation requires reviewed experiments, not automatic adoption.

Checks do not establish online learning benefit.

## Shared memory and version rules

| ID | Requirement |
| --- | --- |
| M01 | Preserve source hashes, applicability, diagnoses, alternatives, decisions, predictions, falsifications and outcomes, including keep. |
| M08 | Preserve positive, negative and inconclusive trial experience separately from learning state. Record each alternative's mechanism, physical prediction, frozen criteria, budget, comparison design, reference/control outcomes, retention and source hashes. A failed trial rules out that tested intervention under its stated conditions, not a broad cause. Reject an identical previously ineffective learner signal only when explicitly retrying the same origin and controls. L4 receives physical predictions/outcomes without old implementations. |
| V01 | Freeze rules, skills and context actually loaded for each model call. Rule/skill changes create a method version; do not hot-edit a running trial. |
| V02 | Snapshot actual source, including used uncommitted/untracked files. Git labels name versions; content hashes identify them. |
| V03 | Default to fresh lineage. Resume only from an explicit checkpoint and method identity; never implicitly select another directory's latest state. |

## Human knowledge

Knowledge entries are testable priors, not task-contract overrides or automatic lessons. Preserve applicability, counterexamples and sources. Promoting an observation to a rule is a separate method change.

Stage-specific priors E001/E002/E004/E005 are owned by `rl-diagnose`; E003 is owned by `trial-review`. General knowledge without a clear stage owner stays here.

Entries use `id`, `kind`, `status`, `applies_to`, `trigger`, `advice`, `does_not_apply`, `check`, `owner`. Preserve conflicting claims and their sources. Keep long derivations in `skills/references/` and index them here.

- [Skill references](skills/references/skill_references.md) (owner: initialization): G01 course structure; P1 approach and align; P2 establish coupling; P3 change state under coupling; P4 decouple at the target relation; P5 settle and withdraw; I01 invariants. Supplied to both initialization phases as reference, not as task obligations.

## Experiment storage

**V04 One experiment, one root.** Store the unified initialization, explicit attempts, all feedback rounds, candidate trials, selections and repair receipts beneath one experiment directory. Keep checkpoint updates scoped to their attempt/branch.
