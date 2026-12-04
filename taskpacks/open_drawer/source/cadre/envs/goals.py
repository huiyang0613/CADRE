"""Independent tensor translation of pinned native LIBERO goal predicates.

Native goal metadata comes from parsed BDDL and native ObjectState/SiteObject
instances, never CADRE descriptor final_constraints or reward parameters. These
predicates deliberately retain LIBERO's center-point and contact semantics even
where CADRE rewards impose stricter physical conditions.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


class UnsupportedNativeGoal(ValueError):
    pass


@dataclass(frozen=True)
class GoalTerm:
    operator: str
    subject: str
    reference: str | None = None
    site: str | None = None
    parent: str | None = None
    size: tuple[float, float, float] | None = None
    joints: tuple[str, ...] = ()
    comparison: str | None = None
    threshold: float | None = None
    aggregate: str | None = None
    native_expression: tuple[str, ...] = field(default_factory=tuple)


class NativeGoalEvaluator:
    """Pure tensor native evaluator; CPU tensors are allowed for unit parity tests."""

    def __init__(self, terms):
        self.terms = tuple(terms)
        if not self.terms:
            raise UnsupportedNativeGoal("Native goal is empty")

    @property
    def contact_pairs(self):
        return sorted({tuple(sorted((term.subject, reference))) for term in self.terms
                       for reference in [term.parent if term.operator == "on_site" else term.reference]
                       if reference and term.operator in {"contact", "on_object", "in_object", "stack", "on_site"}})

    def evaluate(self, state, native_contacts):
        position = state["gripper"]["position"]
        result = torch.ones(position.shape[0], dtype=torch.bool, device=position.device)
        false = torch.zeros_like(result)
        for term in self.terms:
            p = state["bodies"][term.subject]["position"] if term.operator != "joint" else None
            if term.operator == "true":
                passed = torch.ones_like(result)
            elif term.operator == "joint":
                q = torch.stack([state["joints"][joint] for joint in term.joints], -1)
                operations = {"lt": torch.lt, "gt": torch.gt, "ge": torch.ge}
                matches = operations[term.comparison](q, term.threshold)
                passed = matches.any(-1) if term.aggregate == "any" else matches.all(-1)
            elif term.operator == "up":
                passed = p[:, 2] >= 1.0
            elif term.operator == "contact":
                passed = native_contacts.get(tuple(sorted((term.subject, term.reference))), false)
            elif term.operator in {"in_site", "on_site"}:
                site = state["sites"][term.site]
                size = torch.as_tensor(term.size, dtype=p.dtype, device=p.device)
                if term.operator == "in_site":
                    half = (site["rotation"] @ size).abs()
                    low = site["position"] - half
                    low = low.clone()
                    low[:, 2] -= .01
                    passed = ((p > low) & (p < site["position"] + half)).all(-1)
                else:
                    # Native multiplies by R (not R.T); retain that behavior.
                    delta = (site["rotation"] @ (p - site["position"])[..., None]).squeeze(-1)
                    passed = ((delta[:, 2] > size[2] - .005) & (delta[:, 2] < size[2] + .10)
                              & (delta[:, :2].abs() < size[:2]).all(-1))
                    if term.parent:
                        passed &= native_contacts.get(tuple(sorted((term.subject, term.parent))), false)
            elif term.operator == "on_object":
                ref = state["bodies"][term.reference]["position"]
                passed = ((ref[:, 2] <= p[:, 2]) & (torch.linalg.vector_norm(ref[:, :2] - p[:, :2], dim=-1) < .03)
                          & native_contacts.get(tuple(sorted((term.subject, term.reference))), false))
            elif term.operator in {"in_object", "stack"}:
                ref = state["bodies"][term.reference]["position"]
                half = torch.as_tensor(term.size, dtype=p.dtype, device=p.device)
                low = ref - half
                low = low.clone()
                low[:, 2] -= .01
                passed = (((p > low) & (p < ref + half)).all(-1)
                          & native_contacts.get(tuple(sorted((term.subject, term.reference))), false))
                if term.operator == "stack":
                    passed &= p[:, 2] > ref[:, 2]
            else:
                raise UnsupportedNativeGoal(f"Unknown compiled native operator {term.operator}")
            result &= passed
        return result
