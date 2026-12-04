"""Versioned, compositional constraint expressions executed on batched Torch states.

The language and reward aggregation are fixed. Generated programs are descriptor
data, not Python plugins. Definitions are pure expressions; explicit registers
provide per-environment temporal state. Missing observations are errors.
"""
from __future__ import annotations

import copy
import math
import re

import torch

from cadre.experiments.constraint_scores import ConstraintScoreSession
from cadre.rewards.tensor_constraints import evaluate

VERSION = "cadre.constraint_program.v1"
# Smallest denominator magnitude of "div".
DIV_EPSILON = 1e-6
# Largest argument of "exp"; exp(80) is finite in float32.
EXP_LIMIT = 80.
ARITY = {
    "add": 2, "sub": 2, "mul": 2, "div": 2, "min": 2, "max": 2,
    "lt": 2, "le": 2, "gt": 2, "ge": 2, "eq": 2,
    "and": 2, "or": 2, "not": 1, "neg": 1, "abs": 1,
    "sqrt": 1, "exp": 1, "tanh": 1, "sigmoid": 1,
    "where": 3, "clamp": 3, "norm": 1, "sum": 1, "mean": 1,
    "amin": 1, "amax": 1, "all": 1, "any": 1,
    "dot": 2, "matvec": 2, "transpose": 1, "index": 1, "stack": None,
}
ROOTS = {"state", "initial", "constraint", "base", "stages", "memory", "next"}
VALIDATION_VERSION = "cadre.constraint_program.validation.dag.v2"
MAX_EXPRESSION_NODES = 8192
MAX_EXPRESSION_DEPTH = 48
MAX_REGISTERS = 64


def _diagnostic_snapshot(value):
    """Keep evidence independent of mutable reward arrays and shared history."""
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, dict):
        return {name: _diagnostic_snapshot(item) for name, item in value.items()}
    return copy.deepcopy(value)


def identity_program():
    return {"version": VERSION, "definitions": {}, "memory": {},
            "outputs": {"score": {"read": ["base", "score"]},
                        "complete": {"read": ["base", "complete"]}}}


def is_pair_key(path, index):
    """A contacts/support_contacts entry is keyed by an entity pair, written as a two-name list."""
    key = path[index]
    return (index == 2 and path[0] == "state" and path[1] in PAIR_GROUPS and isinstance(key, list) and len(key) == 2
            and all(isinstance(k, str) and k and not k.startswith("__") for k in key))


PAIR_GROUPS = ("contacts", "support_contacts")


def language_spec():
    return {"version": VERSION, "operations": ARITY, "roots": sorted(ROOTS),
            "validation": {"version": VALIDATION_VERSION,
                "max_stored_expression_nodes": MAX_EXPRESSION_NODES,
                "max_reference_expanded_depth": MAX_EXPRESSION_DEPTH, "max_registers": MAX_REGISTERS,
                "counting": "Each stored const/read/ref/op occurrence counts once. A ref counts as one node; its definition body is validated/counts once across the whole program, not once per reference. Identical inline copies count separately. Depth starts at zero and includes each reference hop.",
                "errors": "Validation errors identify the input path and measured count/depth when a limit is exceeded. Shared definitions still propagate forbidden memory/next reads to each use context."},
            "syntax": {"constant": {"const": 0.1}, "read": {"read": ["state", "gripper", "aperture_fraction"]},
                       "pair_read": {"read": ["state", "support_contacts", ["subject_name", "support_name"]]},
                       "definition_reference": {"ref": "name"}, "expression": {"op": "add", "args": [{"const": 1}, {"const": 2}]}},
            "roles": ["$subject", "$reference", "$support", "$interaction_body", "$joint", "$site"],
            "temporal_semantics": "memory contains previous registers; next is computed simultaneously from old memory. Outputs may read next. Registers reset ONLY for reset environments. initial expressions cannot read memory/next.",
            "outputs": {"required": ["score", "complete"], "optional": ["valid", "phase", "hold_valid", "acquired"],
                        "score": "finite [N] float in [0,1]", "complete": "[N] bool",
                        "valid": "[N] bool; false invalidates previously latched completion",
                        "phase": "nonnegative integer-valued [N] number; label via phase_names",
                        "hold_valid": "optional [N] bool propagated to shared object holding history",
                        "acquired": "optional [N] bool accumulated in shared object acquisition history"},
            "diagnostics": "Optional named scalar expressions, recorded for diagnosis. No reward contribution by themselves.",
            "action": "state.action.raw and state.action.applied are [N,7]: the policy command that produced this state, before and after clipping to [-1,1] (translation 3, rotation 3, gripper; negative gripper = open). A state no action produced, such as a reset, reads zeros. The action may shape score and diagnostics, e.g. a penalty on large raw commands; complete, valid, phase, hold_valid, acquired, registers, course targets and course potentials cannot read it.",
            "dependencies": "Optional stage-id list replaces this stage's existing prerequisite list; must remain a DAG in descriptor order.",
            "reductions": "Reduce last non-batch axis; index uses integer index, axis=-1 by default. Never reduce or index the environment axis.",
            "extension": "New derived functions are composed in definitions using these generic numeric/logic operators; no task/failure-specific edit whitelist.",
            "base": "Frozen original evaluator's score, complete and details are available as building blocks; initial descriptors have no program and execute the original path unchanged."}


def validate_program(program):
    program_validation_metrics(program)
    return program


def reads_action(program, expr):
    """Whether an expression reads state.action, directly or through the program's definitions."""
    memo = {}

    def walk(e):
        if not isinstance(e, dict):
            return False
        if "read" in e:
            return list(e["read"][:2]) == ["state", "action"]
        if "ref" in e:
            name = e["ref"]
            if name not in memo:
                memo[name] = False
                memo[name] = walk(program["definitions"].get(name))
            return memo[name]
        return any(walk(arg) for arg in e.get("args", ()))
    return walk(expr)


def program_validation_metrics(program):
    """Validate the definition DAG once and return its actual storage/depth costs.

    Definition summaries retain height and transitive input roots. Reusing a
    summary never bypasses cycle, caller-depth or register-context checks. The
    executable program and runtime evaluation/cache semantics are unchanged.
    """
    if not isinstance(program, dict) or program.get("version") != VERSION:
        raise ValueError("Unknown constraint program version")
    allowed = {"version", "definitions", "memory", "outputs", "diagnostics", "phase_names", "dependencies"}
    if set(program) - allowed or not {"definitions", "memory", "outputs"} <= set(program):
        raise ValueError("Invalid program members")
    definitions, registers, outputs = program["definitions"], program["memory"], program["outputs"]
    if not all(isinstance(x, dict) for x in (definitions, registers, outputs, program.get("diagnostics", {}))):
        raise ValueError("Program sections must be mappings")
    if not {"score", "complete"} <= set(outputs) or set(outputs) - {"score", "complete", "valid", "phase", "hold_valid", "acquired"}:
        raise ValueError("Invalid program outputs")
    for name in (*definitions, *registers, *program.get("diagnostics", {})):
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", name):
            raise ValueError("Invalid program identifier")
    if len(registers) > MAX_REGISTERS:
        raise ValueError(f"Program register budget exceeded: registers={len(registers)} > limit={MAX_REGISTERS} at /memory")
    count, max_depth = 0, 0
    summaries, active = {}, []

    def fail(message, pointer):
        raise ValueError(f"{message} at {pointer}")

    def check_depth(depth, pointer):
        nonlocal max_depth
        max_depth = max(max_depth, depth)
        if depth > MAX_EXPRESSION_DEPTH:
            fail(f"Program depth budget exceeded: depth={depth} > limit={MAX_EXPRESSION_DEPTH}", pointer)

    def definition(name, depth, pointer):
        if not isinstance(name, str) or name not in definitions:
            fail(f"Unknown definition: {name!r}", pointer)
        if name in active:
            fail("Unknown definition or cyclic expression: " + " -> ".join([*active, name]), pointer)
        check_depth(depth, pointer)
        if name not in summaries:
            active.append(name)
            summaries[name] = walk(definitions[name], f"/definitions/{name}", depth)
            active.pop()
        height, roots = summaries[name]
        # A definition first seen at a shallow path may also be called deeply.
        check_depth(depth + height, pointer)
        return height, roots

    def walk(expr, pointer, depth=0):
        nonlocal count
        count += 1
        if count > MAX_EXPRESSION_NODES:
            fail(f"Program node budget exceeded: stored_nodes={count} > limit={MAX_EXPRESSION_NODES}", pointer)
        check_depth(depth, pointer)
        if not isinstance(expr, dict):
            fail("Expression must be an object", pointer)
        height, roots = 0, {}
        if set(expr) == {"const"}:
            def finite(x):
                if isinstance(x, list):
                    return bool(x) and all(finite(v) for v in x)
                return isinstance(x, (bool, int, float)) and math.isfinite(x)
            if not finite(expr["const"]):
                fail("Constants must be finite numeric/bool tensors", pointer)
        elif set(expr) == {"read"}:
            p = expr["read"]
            if not isinstance(p, list) or len(p) < 2 or not isinstance(p[0], str) or p[0] not in ROOTS:
                fail("Unavailable program input root", pointer)
            if any(not is_pair_key(p, i) and (not isinstance(k, (str, int)) or isinstance(k, bool)
                   or (isinstance(k, str) and k.startswith("__"))) for i, k in enumerate(p)):
                fail("Invalid observation path", pointer)
            if p[0] in {"memory", "next"} and p[1] not in registers:
                fail("Unknown temporal register", pointer)
            if p[0] == "initial" and p[1] == "action":
                fail("A reset state has no action", pointer)
            roots[p[0]] = pointer
            if p[0] == "state" and p[1] == "action":
                # The action may shape scores and diagnostics, never completion, gates or registers.
                roots["action"] = pointer
        elif set(expr) == {"ref"}:
            child_height, roots = definition(expr["ref"], depth + 1, pointer)
            height = 1 + child_height
        elif "op" in expr:
            op, args = expr["op"], expr.get("args")
            if not isinstance(op, str) or op not in ARITY or not isinstance(args, list) or not args or (ARITY[op] is not None and len(args) != ARITY[op]):
                fail("Unsupported operation or arity", pointer)
            extras = {"axis", "index"} if op == "index" else set()
            if set(expr) - {"op", "args"} - extras:
                fail("Unexpected expression arguments", pointer)
            if op == "index" and (type(expr.get("index")) is not int or type(expr.get("axis", -1)) is not int or expr.get("axis", -1) == 0):
                fail("Index must select a non-batch axis", pointer)
            for index, arg in enumerate(args):
                child_height, child_roots = walk(arg, f"{pointer}/args/{index}", depth + 1)
                height = max(height, 1 + child_height)
                roots.update(child_roots)
        else:
            fail("Expression must be const/read/ref/op", pointer)
        check_depth(depth + height, pointer)
        return height, roots

    for name in definitions:
        definition(name, 0, f"/definitions/{name}")
    for name, reg in registers.items():
        if not isinstance(reg, dict) or set(reg) != {"initial", "next"}:
            fail("Registers require initial and next expressions", f"/memory/{name}")
        for field, forbidden in (("initial", ("memory", "next", "action")), ("next", ("next", "action"))):
            pointer = f"/memory/{name}/{field}"
            _, roots = walk(reg[field], pointer)
            for root in forbidden:
                if root in roots:
                    fail(f"Unavailable program input root {root!r} via {roots[root]}", pointer)
    for section in ("outputs", "diagnostics"):
        for name, expr in program.get(section, {}).items():
            _, roots = walk(expr, f"/{section}/{name}")
            if section == "outputs" and name != "score" and "action" in roots:
                fail(f"Output {name!r} must not read the action via {roots['action']}", f"/{section}/{name}")
    if "dependencies" in program and (not isinstance(program["dependencies"], list) or any(not isinstance(s, str) for s in program["dependencies"])):
        raise ValueError("Dependencies must name stages")
    names = program.get("phase_names", [])
    if not isinstance(names, list) or any(not isinstance(s, str) for s in names):
        raise ValueError("Phase names must be a list of strings")
    return {"validation_version": VALIDATION_VERSION, "stored_expression_nodes": count,
            "reference_expanded_depth": max_depth, "definitions": len(definitions),
            "registers": len(registers)}


class Program:
    def __init__(self, specification, constraint, *, capture_expression_trace=False):
        self.spec = copy.deepcopy(validate_program(specification))
        self.constraint = constraint
        self.registers = {}
        self.capture_expression_trace = capture_expression_trace
        self.expression_trace = {}
        self.expression_paths = {}
        if capture_expression_trace:
            def index(value, pointer):
                if isinstance(value, dict):
                    if any(key in value for key in ("const", "read", "ref", "op")):
                        self.expression_paths[id(value)] = pointer
                    for key, child in value.items():
                        index(child, pointer + "/" + str(key).replace("~", "~0").replace("/", "~1"))
                elif isinstance(value, list):
                    for key, child in enumerate(value): index(child, pointer + "/" + str(key))
            index(self.spec, "")

    def evaluate(self, context, mask, *, initialize=False):
        like = context["state"]["gripper"]["aperture_fraction"]
        n = len(like)
        if "action" not in context["state"]:
            # A state no action produced (a reset, a captured scene) reads a zero command.
            zero = torch.zeros(n, 7, device=like.device, dtype=like.dtype)
            context = {**context, "state": {**context["state"], "action": {"raw": zero, "applied": zero}}}
        cache = {}
        roles = {"$" + k: self.constraint.get(k) for k in ("subject", "reference", "joint", "site")}
        roles["$interaction_body"] = self.constraint.get("interaction_body", self.constraint["subject"])
        roles["$support"] = self.constraint.get("support", self.constraint.get("reference"))

        def tensor(v):
            if isinstance(v, torch.Tensor):
                return v
            t = torch.as_tensor(v, device=like.device)
            t = t.to(torch.bool if t.dtype == torch.bool else like.dtype)
            return t.unsqueeze(0).expand(n, *t.shape)

        def align(a, b):
            while a.ndim < b.ndim: a = a.unsqueeze(-1)
            while b.ndim < a.ndim: b = b.unsqueeze(-1)
            return a, b

        def compute(e):
            if "const" in e: return tensor(e["const"])
            if "read" in e:
                value = context
                for key in e["read"]:
                    if isinstance(key, list):
                        # Contact maps are keyed by entity pairs; a pair is read with a two-name list.
                        if any(isinstance(k, str) and k.startswith("$") and roles.get(k) is None for k in key):
                            raise ValueError(f"Unavailable role in {key}")
                        key = tuple(roles[k] if isinstance(k, str) and k.startswith("$") else k for k in key)
                    elif isinstance(key, str) and key.startswith("$"):
                        if roles.get(key) is None: raise ValueError(f"Unavailable role {key}")
                        key = roles[key]
                    try: value = value[key]
                    except (KeyError, IndexError, TypeError) as ex: raise ValueError(f"Unavailable observation: {e['read']}") from ex
                return tensor(value)
            if "ref" in e:
                name = e["ref"]
                if name not in cache: cache[name] = expr(self.spec["definitions"][name])
                return cache[name]
            op = e["op"]; args = [expr(x) for x in e["args"]]
            if op in {"add", "sub", "mul", "div", "min", "max", "lt", "le", "gt", "ge", "eq", "and", "or"}:
                a, b = align(*args)
                if op in {"and", "or"}:
                    if a.dtype != torch.bool or b.dtype != torch.bool: raise ValueError("Logical inputs must be bool")
                    return (a & b) if op == "and" else (a | b)
                if op == "div":
                    # Denominators within DIV_EPSILON of zero keep their sign at that magnitude, so a
                    # quotient stays finite for every state.
                    a, b = a.to(torch.promote_types(a.dtype, torch.float32)), b.to(torch.promote_types(b.dtype, torch.float32))
                    return a / torch.where(b >= 0, b.clamp(min=DIV_EPSILON), b.clamp(max=-DIV_EPSILON))
                funcs = {"add": torch.add, "sub": torch.sub, "mul": torch.mul,
                         "min": torch.minimum, "max": torch.maximum, "lt": torch.lt, "le": torch.le,
                         "gt": torch.gt, "ge": torch.ge, "eq": torch.eq}
                return funcs[op](a, b)
            a = args[0]
            if op == "not":
                if a.dtype != torch.bool: raise ValueError("Logical input must be bool")
                return ~a
            if op == "sqrt": return torch.sqrt(a.clamp(min=0))
            if op == "exp": return torch.exp(a.clamp(max=EXP_LIMIT))
            if op in {"neg", "abs", "tanh", "sigmoid"}: return getattr(torch, op)(a)
            if op == "where":
                if a.dtype != torch.bool: raise ValueError("where condition must be bool")
                b, c = align(args[1], args[2]); a, b = align(a, b)
                return torch.where(a, b, c)
            if op == "clamp":
                a, b = align(a, args[1]); a, c = align(a, args[2])
                return torch.minimum(torch.maximum(a, b), c)
            if op == "stack": return torch.stack(args, dim=-1)
            if a.ndim < 2: raise ValueError("Operation cannot reduce/index the environment axis")
            if op == "index":
                axis = e.get("axis", -1) % a.ndim
                if axis == 0: raise ValueError("Cannot index the environment axis")
                return a.select(axis, e["index"])
            if op == "transpose":
                if a.ndim < 3: raise ValueError("Transpose requires batched matrices")
                return a.transpose(-1, -2)
            if op == "matvec": return (a @ args[1].unsqueeze(-1)).squeeze(-1)
            if op == "dot":
                b = args[1]
                if b.ndim < 2: raise ValueError("Operation cannot reduce/index the environment axis")
                while a.ndim < b.ndim: a = a.unsqueeze(1)
                while b.ndim < a.ndim: b = b.unsqueeze(1)
                return (a * b).sum(-1)
            if op == "norm": return torch.linalg.vector_norm(a, dim=-1)
            if op in {"all", "any"} and a.dtype != torch.bool: raise ValueError("Logical reduction requires bool")
            return getattr(torch, op)(a, dim=-1)

        self.expression_trace = {}
        if self.capture_expression_trace:
            def expr(e):
                value = compute(e)
                # Exact scalar condition values, keyed by executable JSON
                # pointer. Large geometric arrays remain in physical evidence.
                if value.shape == (n,):
                    self.expression_trace[self.expression_paths[id(e)]] = value.detach().clone()
                return value
        else:
            expr = compute
        context = dict(context)
        context["memory"] = self.registers
        if initialize or not self.registers:
            for name, reg in self.spec["memory"].items():
                value = expr(reg["initial"])
                if name not in self.registers: self.registers[name] = value.clone()
                selected = mask.reshape(n, *([1] * (value.ndim - 1)))
                self.registers[name] = torch.where(selected, value, self.registers[name])
            cache.clear()
        following = {name: expr(reg["next"]) for name, reg in self.spec["memory"].items()}
        if initialize: following = dict(self.registers)
        for name, value in following.items():
            if value.shape != self.registers[name].shape or value.dtype != self.registers[name].dtype:
                raise ValueError("Register shape/type changed")
            torch._assert_async(torch.isfinite(value).all(), "Non-finite temporal register")
        context["next"] = following
        cache.clear()
        outputs = {name: expr(e) for name, e in self.spec["outputs"].items()}
        outputs.setdefault("valid", torch.ones_like(like, dtype=torch.bool))
        outputs.setdefault("phase", tensor(context["base"].get("details", {}).get("phase_index", 0)))
        if outputs["phase"].dtype != torch.bool:
            outputs["phase"] = outputs["phase"].to(like.dtype)
        for name, value in outputs.items():
            if value.shape != (n,): raise ValueError(f"Output {name} must have shape [N]")
            if name in {"complete", "valid", "hold_valid", "acquired"}:
                if value.dtype != torch.bool: raise ValueError(f"Output {name} must be bool")
            else:
                if not value.is_floating_point(): raise ValueError(f"Output {name} must be numeric")
                torch._assert_async(torch.isfinite(value).all(), "Non-finite constraint output")
        torch._assert_async(((outputs["score"] >= 0) & (outputs["score"] <= 1)).all(), "Constraint satisfaction outside [0,1]")
        torch._assert_async(((outputs["phase"] >= 0) & (outputs["phase"] == outputs["phase"].floor())).all(), "Phase must be a nonnegative integer")
        if self.spec.get("phase_names"):
            torch._assert_async((outputs["phase"] < len(self.spec["phase_names"])).all(), "Phase index lacks a label")
        diagnostics = {name: expr(e) for name, e in self.spec.get("diagnostics", {}).items()}
        for value in diagnostics.values():
            if value.shape != (n,): raise ValueError("Diagnostics must have shape [N]")
            torch._assert_async(torch.isfinite(value).all(), "Non-finite diagnostic")
        for name, value in following.items():
            selected = mask.reshape(n, *([1] * (value.ndim - 1)))
            self.registers[name] = torch.where(selected, value, self.registers[name])
        return outputs, diagnostics


class ProgramConstraintScoreSession(ConstraintScoreSession):
    """Inherit frozen aggregation, optionally preserving separate diagnostic evidence.

    ``basic`` keeps the original result format and execution path. The opt-in
    ``preserve_v1`` format adds ``base_diagnostics`` (score, complete, details
    before programs update shared history) and ``program_diagnostics`` (outputs
    and custom diagnostics). Only explicit program outputs affect shared history.
    """
    def __init__(self, descriptor, config, *, device="cuda", diagnostics_mode="basic", capture_expression_trace=False):
        if diagnostics_mode not in {"basic", "preserve_v1"}:
            raise ValueError("Unknown constraint program diagnostics mode")
        self.diagnostics_mode = diagnostics_mode
        super().__init__(descriptor, config, device=device)
        self.programs = {i: Program(s["constraint"]["program"], s["constraint"],
                                   capture_expression_trace=capture_expression_trace)
                         for i, s in enumerate(self.stages) if "program" in s["constraint"]}
        self.program_results = {}
        self.base_diagnostics = {}
        for i, program in self.programs.items():
            if "dependencies" in program.spec:
                deps = program.spec["dependencies"]
                if len(set(deps)) != len(deps) or any(s not in self.stage_ids[:i] for s in deps):
                    raise ValueError("Program dependencies must be an ordered DAG")
                self.dependencies[i] = tuple(self.stage_ids.index(s) for s in deps)
                if i not in self.dependency_gated_indices: self.dependency_gated_indices.append(i)

    def _observe_contracts(self, state, mask, *, initialize=False):
        super()._observe_contracts(state, mask, initialize=initialize)
        if self.diagnostics_mode == "preserve_v1" and self.programs:
            # Take the physical measurement before *any* program can modify
            # holding/acquisition history, including other stages of this body.
            self.base_diagnostics = _diagnostic_snapshot(super()._measure(state)[0])
        preceding = {}
        for i, (stage, constraint) in enumerate(zip(self.stages, self.runtime_stages)):
            if not self.programs: break
            base = evaluate(constraint, state, self.config, self.initial)
            if i in self.programs:
                context = {"state": state, "initial": self.initial, "constraint": stage["constraint"],
                           "base": base, "stages": preceding}
                out, diagnostics = self.programs[i].evaluate(context, mask, initialize=initialize)
                self.program_results[i] = (out, diagnostics)
                history = self.initial["bodies"][constraint["subject"]]
                if "hold_valid" in out:
                    history["contract_hold_valid"] = torch.where(mask, out["hold_valid"], history["contract_hold_valid"])
                if "acquired" in out: history["contract_seen_acquisition"] |= out["acquired"] & mask
                preceding[stage["id"]] = {**out, "diagnostics": diagnostics}
            else:
                preceding[stage["id"]] = base

    def _measure(self, state):
        results, scores, complete, final, final_constraints = super()._measure(state)
        if self.diagnostics_mode == "preserve_v1":
            # Until a program is introduced no one can overwrite physical
            # history. Reuse this measurement instead of evaluating it twice.
            if not self.programs:
                self.base_diagnostics = _diagnostic_snapshot(results)
            for sid, result in results.items():
                result["base_diagnostics"] = _diagnostic_snapshot(self.base_diagnostics[sid])
        for i, (out, diagnostics) in self.program_results.items():
            result = results[self.stage_ids[i]]
            scores[:, i], complete[:, i] = out["score"], out["complete"] & out["valid"]
            result["score"], result["complete"] = scores[:, i], complete[:, i]
            details = {"program_active": True, "phase_index": out["phase"],
                "program_valid": out["valid"], "raw_score": out["score"], "raw_complete": out["complete"],
                "hold_valid": out.get("hold_valid", out["valid"]),
                "completion_retained": torch.zeros_like(out["valid"])}
            if self.diagnostics_mode == "preserve_v1":
                base = result["base_diagnostics"]["details"]
                # Program validity is a completion gate, not physical evidence
                # of holding. An absent base signal remains conservatively false.
                details["hold_valid"] = out.get("hold_valid", base.get("hold_valid", torch.zeros_like(out["valid"])))
                result["program_diagnostics"] = _diagnostic_snapshot({"outputs": out, "diagnostics": diagnostics})
                if self.programs[i].capture_expression_trace:
                    result["program_diagnostics"]["expression_trace"] = _diagnostic_snapshot(self.programs[i].expression_trace)
            else:
                # Program diagnostics may share names with evaluator details; they are kept as written.
                details.update(diagnostics)
            result["details"] = details
        return results, scores, complete, final, final_constraints

    def _refresh_contract_completion(self, results):
        old, counts = self.completed.clone(), self.counters.clone()
        super()._refresh_contract_completion(results)
        for i, (out, _) in self.program_results.items():
            self.completed[:, i] = old[:, i] & out["valid"]
            self.counters[:, i] = torch.where(out["valid"], counts[:, i], torch.zeros_like(counts[:, i]))
