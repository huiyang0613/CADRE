"""A decomposition may bind a phrase directly to one entity ID (or the gripper); unknown IDs are still rejected."""
import copy
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'runtime/source'))
from cadre.feedback.revisions import _validate_descriptor

R0 = ROOT/'initializations/insert_microwave/init_1/r0_descriptors.json'


def descriptor():
    return copy.deepcopy(next(iter(json.loads(R0.read_text()).values())))


def test_string_bindings_validate():
    value = descriptor()
    value['bindings']['the microwave'] = 'microwave_1'
    value['bindings']['gripper'] = 'gripper'
    _validate_descriptor(value)


def test_unknown_string_binding_is_rejected():
    value = descriptor()
    value['bindings']['the plate'] = 'plate_1'
    with pytest.raises(ValueError, match='unknown entity'):
        _validate_descriptor(value)
