# Offline task agent contract

Inputs: full task instruction, labelled initial RGB, scene instance registry,
available CAD geometry/site/joint metadata. Ground-truth identity binding is
allowed. BDDL goal/obj_of_interest, future demonstrations, and task-specific
reward code are excluded.

Return a `cadre.descriptor.v1` JSON object: bindings, variable stages with
dependencies, executable operator constraints, final simultaneous requirements,
uncertainties and source evidence. Use supported operators and geometry resource
names. Never invent metric geometry from a single image. Preserve entity identity
after initial spatial selection. Add only final goals supported by the task
instruction. Mark optional execution prerequisites separately. Do not force
every task to be grasp then place. Do not encode task-specific tolerances,
weights or arbitrary executable code. Missing geometry/ambiguous identities
produce `needs_review`, not guessed constraints. Generated descriptions are
validated by the numerical interpreter before use.
