"""Task-generic view of descriptor stages for diagnosis and revision.

A stage's reward program is the unit that feedback reads, edits and reviews.
Declared tasks (shared initialization) give every stage its own program and no
phase contract; the program is named by the stage ID. Template descriptors attach
a phase contract whose template_id names a program that several tasks share.

Contract-based features (event rules, event-definition and geometric revisions,
placement strategies) apply only to stages that carry a phase contract.
"""
from __future__ import annotations


def contract(stage):
    """The stage's phase contract, or None for a declared stage."""
    return stage["constraint"].get("phase_contract") or None


def template_id(stage):
    """The program identity used by feedback, memory and trial review."""
    value = contract(stage)
    return value["template_id"] if value else stage["id"]

