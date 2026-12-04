"""Small simulator adapters; training and evidence remain shared."""
from importlib import import_module
from ..config import backend_name


def get_backend(cfg):
    if backend_name(cfg) != "isaac_physx":
        raise ValueError("CADRE runs on Isaac Lab (isaac_physx)")
    # LIBERO scenes and official Isaac Lab tasks share Isaac PhysX, the learner and checkpoints;
    # only the scene adapter differs.
    return import_module("cadre.framework.backends." + ("isaaclab" if is_isaaclab(cfg) else "isaac"))


def is_isaaclab(cfg):
    return bool(cfg.get("isaaclab"))
