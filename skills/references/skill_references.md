# Skill references

Reference knowledge for the initialization agent (task decomposition, R0 and curriculum). Entries describe interaction primitives by the physical relation between the robot and an object, not by task or object type. They are testable priors, not task obligations, constraints or answers for a specific task. Decide yourself which primitives a task composes and in what order. Adapt every entry to the measured scene and instruction; when a design departs from an entry, say why in `review_notes`; ignore entries that do not apply.

Each entry uses the [Human knowledge](../../AGENT_RULES.md#human-knowledge) fields.

Most manipulation instructions compose these transitions: approach → couple → change state under coupling → decouple → settle and withdraw.

## G01 — Course structure

| Field | Value |
|---|---|
| id | G01 |
| kind | curriculum_design |
| status | reference |
| applies_to | Every data-defined curriculum |
| trigger | Designing courses before `full_task` |
| advice | 1. Each course adds one primitive transition (P1–P5) to the previous course's target. 2. Credit for a primitive counts only while the relation it depends on holds; for example, P3 progress only while the P2 coupling holds. 3. A course target must not be satisfiable by a state that breaks a property task success requires (see I01); an intermediate coupling that a later course releases is allowed. 4. Give each course a horizon that covers its transition: estimate the control steps from the measured distances and the controller limits, then add margin. |
| does_not_apply | A task with one transition, where a course would repeat `full_task` |
| check | Consecutive course targets differ by one primitive transition; every P3/P4 term names its gating relation; each horizon is justified in review notes |
| owner | initialization |

## P1 — Approach and align

| Field | Value |
|---|---|
| id | P1 |
| kind | interaction_primitive |
| status | reference |
| applies_to | Bringing an end effector to a pre-contact pose relative to a target region of an object |
| trigger | Any primitive that needs contact at a specific region |
| advice | Measure the pose relation (position and, where it matters, orientation) between the end-effector frame and the target region from live poses. Credit the relation itself, not contact; contact before alignment is not progress. |
| does_not_apply | Contact-free tasks |
| check | A state with contact but no alignment scores no more than an aligned, contact-free state |
| owner | initialization |

## P2 — Establish coupling

| Field | Value |
|---|---|
| id | P2 |
| kind | interaction_primitive |
| status | reference |
| applies_to | Creating a contact relation that makes an object (or a movable part) follow the end effector |
| trigger | Any primitive that moves an object through the robot |
| advice | Certify coupling from measured contacts that constrain the object, such as opposing finger contacts, and from the object following the end effector over consecutive steps. Single-point contact or pushing is not coupling. Keep establishing coupling and using it as separate targets. |
| does_not_apply | Instructions that move an object by pushing |
| check | The initial scene, a single-contact state and a pushed-object state do not satisfy the coupling target |
| owner | initialization |

## P3 — Change state under coupling

| Field | Value |
|---|---|
| id | P3 |
| kind | interaction_primitive |
| status | reference |
| applies_to | Changing an object's pose or a joint coordinate while it is coupled to the end effector |
| trigger | Displacement, transport or actuation stages |
| advice | Accumulate progress only while the P2 coupling holds. Measure progress along the target state (position in the goal region's frame, height above a support, joint coordinate) from live poses. Keep a share of the potential on the coupling itself, so the coupling keeps its learner signal. |
| does_not_apply | Non-prehensile instructions |
| check | Moving the object without coupling scores no P3 progress |
| owner | initialization |

## P4 — Decouple at the target relation

| Field | Value |
|---|---|
| id | P4 |
| kind | interaction_primitive |
| status | reference |
| applies_to | Ending the coupling so the object reaches its target relation (supported, inside a region, joint at a value) |
| trigger | Stages whose final relation holds without the robot |
| advice | Bring the coupled object into the target's neighbourhood first (the C4 transport course). The target relation may then be reached at or after release, as in a success state; do not require it while still coupled unless task success requires the coupling. Count a release as progress only from the target's neighbourhood; a release elsewhere is not progress. |
| does_not_apply | Tasks that end while coupled |
| check | Releasing away from the target does not satisfy the target; no course requires the target relation while coupled unless task success does |
| owner | initialization |

## P5 — Settle and withdraw

| Field | Value |
|---|---|
| id | P5 |
| kind | interaction_primitive |
| status | reference |
| applies_to | Confirming the target relation persists without the robot |
| trigger | Final stages after P4 |
| advice | Require no end-effector contact with the object, the target relation held for several consecutive steps, and the end effector clear of the object. |
| does_not_apply | Tasks without a decoupled final state |
| check | A relation that breaks within the hold window after release does not satisfy the target |
| owner | initialization |

## I01 — Invariants

| Field | Value |
|---|---|
| id | I01 |
| kind | curriculum_design |
| status | reference |
| applies_to | Properties that task success requires to persist from the initial scene |
| trigger | Any stage before the one that needs the property |
| advice | Identify properties that task success itself requires to persist, such as other objects staying in place or an existing support relation that success needs. Preserve them in every earlier course target and potential: a state that breaks them must not satisfy a target or raise the potential. A property only an intermediate state needs, such as a coupling, a pose or a height, is not an invariant; later courses may change it. Where this entry and the course rules C1–C4 differ, the course rules apply. |
| does_not_apply | Properties the instruction itself changes; properties task success does not constrain, such as an orientation success does not require |
| check | A state that breaks a success-required invariant fails every earlier course target; no invariant names a property task success does not constrain |
| owner | initialization |
