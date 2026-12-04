"""Portable physical evidence independent of simulator imports."""
# Fields of state["action"], each [N, 7]: the raw policy output and the command applied after clipping to [-1, 1].
ACTION_FIELDS = ("raw", "applied")


def with_action(state, actions):
    """A copy of a snapshot carrying the policy action that produced it."""
    return {**state, "action": {"raw": actions, "applied": actions.clamp(-1, 1)}}


def portable_state(state, index):
    """Existing full trajectory schema consumed by CADRE's offline feedback."""
    out = {}
    for key, value in state.items():
        if key in ("contacts", "support_contacts", "native_contacts"):
            out[key] = [list(pair) for pair, flags in value.items() if bool(flags[index])]
        elif key == "joints":
            out[key] = {name: float(v[index]) for name, v in value.items()}
        elif key in ("gripper", "robot", "action"):
            out[key] = {name: v[index].cpu().tolist() for name, v in value.items()}
        else:
            out[key] = {name: {field: (v.cpu().tolist() if field == "half_size" and v.ndim == 1 else v[index].cpu().tolist())
                               for field, v in entry.items()} for name, entry in value.items()}
    return out
