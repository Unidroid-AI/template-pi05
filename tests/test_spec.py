# Copyright (c) 2026, Nepher Robotics
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The shared spec and the action transforms. They need neither JAX nor OpenPI (one test uses OpenPI if present)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "brain"))

import adapt  # noqa: E402
import spec  # noqa: E402


def test_defaults_match_the_released_checkpoint():
    parsed = spec.Spec.from_config({"horizon": 15, "action_dim": 8})
    assert parsed == spec.Spec()
    assert parsed.delta_mask == (True,) * 7
    assert parsed.asset_id == "droid" and not parsed.lora


def test_agent_yaml_of_this_template_parses():
    pytest.importorskip("brain_comm")
    parsed = spec.Spec.from_agent_yaml(ROOT / "agent.yaml")
    assert parsed == spec.Spec()


def test_other_robot_from_config():
    parsed = spec.Spec.from_config(
        {
            "horizon": 10,
            "action_dim": 7,
            "state_dim": 7,
            "delta_dims": 6,
            "asset_id": "my-arm",
            "lora": True,
            "observation": {"cameras": "front, hand", "image_hw": "126x224"},
        }
    )
    assert parsed.cameras == ("front", "hand")
    assert parsed.delta_mask == (True,) * 6
    assert parsed.lora and parsed.asset_id == "my-arm"
    assert spec.camera_keys(parsed) == ("observation.images.front", "observation.images.hand")


@pytest.mark.parametrize(
    "bad",
    [
        {"horizon": 0},
        {"action_dim": 40},
        {"delta_dims": 9},
        {"state_dim": 1, "delta_dims": 0},
        {"asset_id": "a/b"},
        {"cameras": ("only-one",)},
    ],
)
def test_invalid_spec_is_rejected(bad):
    with pytest.raises(ValueError):
        spec.Spec(**bad)


def test_action_chunk_survives_the_train_and_serve_transforms():
    """Dataset actions are absolute. Training turns them into deltas; inference must give the same numbers back."""
    rng = np.random.default_rng(0)
    robot = spec.Spec()
    state = rng.normal(size=robot.state_dim).astype(np.float32)
    actions = rng.normal(size=(robot.horizon, robot.action_dim)).astype(np.float32)
    actions[:, -1] = rng.integers(0, 2, size=robot.horizon)  # gripper is absolute and binary
    original = actions.copy()

    train = spec.DeltaActions(robot.delta_mask)({"state": state, "actions": actions})
    assert np.allclose(train["actions"][:, :7], actions[:, :7] - state[:7])
    assert np.array_equal(train["actions"][:, 7], actions[:, 7])  # the gripper is untouched
    assert np.array_equal(actions, original)  # the dataset's array was not edited in place

    # The model works at 32 columns: pad, then decode as the brain does.
    padded = np.zeros((robot.horizon, spec.MODEL_ACTION_DIM), dtype=np.float32)
    padded[:, : robot.action_dim] = train["actions"]
    padded_state = np.zeros(spec.MODEL_ACTION_DIM, dtype=np.float32)
    padded_state[: robot.state_dim] = state
    decoded = spec.AbsoluteActions(robot.delta_mask)({"state": padded_state, "actions": padded})
    served = spec.ActionSlice(robot.action_dim)(decoded)["actions"]
    assert served.shape == actions.shape
    assert np.allclose(served, actions, atol=1e-6)


def test_dataset_repack_gives_droid_keys():
    robot = spec.Spec()
    sample = {
        "observation.state": np.arange(8, dtype=np.float32),
        "observation.images.cam_exterior_left": np.zeros((3, 4, 4)),
        "observation.images.cam_wrist": np.ones((3, 4, 4)),
        "observation.images.cam_front": np.ones((3, 4, 4)),
        "action": np.zeros((15, 8), dtype=np.float32),
        "prompt": "pick",
    }
    out = spec.DatasetRepack(robot.cameras)(sample)
    assert out["observation/joint_position"].tolist() == [0, 1, 2, 3, 4, 5, 6]
    assert out["observation/gripper_position"].tolist() == [7]
    assert out["observation/wrist_image_left"].mean() == 1 and out["observation/exterior_image_1_left"].mean() == 0
    assert out["actions"].shape == (15, 8) and out["prompt"] == "pick"
    assert "observation.images.cam_front" not in out


def test_action_windows_repeat_the_last_action_at_the_end():
    actions = np.arange(5, dtype=np.float32)[:, None] * np.ones((1, 2), dtype=np.float32)
    windows = spec.action_windows(actions, 3)
    assert windows.shape == (5, 3, 2)
    assert windows[0, :, 0].tolist() == [0, 1, 2]
    assert windows[3, :, 0].tolist() == [3, 4, 4]
    assert windows[4, :, 0].tolist() == [4, 4, 4]


def test_joint_chunk_follows_action_dim():
    raw = np.tile(np.array([0.1, 0.2, 0.3, 0.9, 5.0], dtype=np.float32), (4, 1))
    chunk = adapt.joint_chunk(raw, 3, 4)
    assert chunk.shape == (3, 4)
    assert chunk[0].tolist() == pytest.approx([0.1, 0.2, 0.3, 1.0])
    with pytest.raises(ValueError):
        adapt.joint_chunk(raw, 5, 4)


def test_transforms_agree_with_openpi():
    """OpenPI's own delta/absolute transforms give the same numbers (skipped where OpenPI is not installed)."""
    pytest.importorskip("jax")
    openpi_transforms = pytest.importorskip("openpi.transforms")
    rng = np.random.default_rng(1)
    state = rng.normal(size=32).astype(np.float32)
    actions = rng.normal(size=(15, 32)).astype(np.float32)
    mask = openpi_transforms.make_bool_mask(7, -1)
    ours = spec.DeltaActions(spec.Spec().delta_mask)({"state": state, "actions": actions})["actions"]
    theirs = openpi_transforms.DeltaActions(mask)({"state": state, "actions": actions.copy()})["actions"]
    assert np.allclose(ours, theirs)
    ours_back = spec.AbsoluteActions(spec.Spec().delta_mask)({"state": state, "actions": ours})["actions"]
    theirs_back = openpi_transforms.AbsoluteActions(mask)({"state": state, "actions": theirs.copy()})["actions"]
    assert np.allclose(ours_back, theirs_back)
