# Stage Rules

Rules for this stage. Cross-stage rules are in [AGENT_RULES.md](../../../AGENT_RULES.md).

| ID | Requirement |
| --- | --- |
| F16 | Maintain the unfinished experiment across startup, training, evaluation, diagnosis, admission, branch trials, selection and continuation. Route unhandled errors and exited owners to the run-local watchdog even after diagnosis completes. Preserve failure artifacts and pin the last valid learning state, method and pending work. A separate Agent proposes a bounded retry or infrastructure patch; require a reproducing regression, unchanged checks and a frozen method revision before recovery. Retry interrupted comparisons in a new namespace from the same certified origin, candidates and trial cap; retain discarded compute and distinguish execution faults from failed learning hypotheses. Preserve rewards, PPO, task/evaluation controls, memory and STOP. Limit repair attempts and automatic resumes; exhausted, corrupt or unsupported recovery stays explicitly blocked. Ordinary candidate rejection and weak learning remain in their own bounded loops; optional presentation failures follow F24. |
