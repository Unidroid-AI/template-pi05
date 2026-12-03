# Copyright (c) 2026, Nepher Robotics
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The robot interface of this brain, declared once in ``agent.yaml``.

Training (``train/ud_train.py``) and inference (``brain/policy.py``) both build
their OpenPI config from :class:`Spec`, so a model cannot be trained with one
set of transforms and served with another.

``agent.yaml`` keys read here (all optional except ``horizon`` and ``action_dim``):

* ``horizon``, ``action_dim``: steps per chunk and width of one command.
* ``observation.cameras``: ``<exterior>,<wrist>``, in that order. The same names
  are the LeRobot video keys ``observation.images.<name>``.
* ``state_dim``: joints plus the gripper (default ``action_dim``).
* ``delta_dims``: how many leading action dims are joint targets that the model
  predicts as a difference from the current state (default ``action_dim - 1``).
  The remaining dims, the gripper, stay absolute.
* ``asset_id``: folder under ``weights/assets/`` that holds ``norm_stats.json``.
* ``lora``: true when the weights were trained with LoRA adapters.

Importing this module needs only numpy. OpenPI is imported inside
:func:`build_train_config`.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

# The checkpoint width of pi0.5. Actions are padded to it, then sliced back to ``action_dim``.
MODEL_ACTION_DIM = 32
CONFIG_NAME = "unidroid_pi05"
DEFAULT_CAMERAS = ("cam_exterior_left", "cam_wrist")
DEFAULT_ASSET_ID = "droid"


@dataclasses.dataclass(frozen=True)
class Spec:
    """Robot interface shared by training and inference."""

    horizon: int = 15
    action_dim: int = 8
    state_dim: int = 8
    delta_dims: int = 7
    cameras: tuple[str, str] = DEFAULT_CAMERAS
    asset_id: str = DEFAULT_ASSET_ID
    lora: bool = False

    def __post_init__(self) -> None:
        if self.horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {self.horizon}")
        if self.state_dim < 2:
            raise ValueError(f"state_dim must hold at least one joint and the gripper, got {self.state_dim}")
        if self.action_dim < 1 or self.action_dim > MODEL_ACTION_DIM:
            raise ValueError(f"action_dim must be 1..{MODEL_ACTION_DIM}, got {self.action_dim}")
        if not 0 <= self.delta_dims <= min(self.state_dim, self.action_dim):
            raise ValueError(
                f"delta_dims must be 0..{min(self.state_dim, self.action_dim)} (state_dim, action_dim), "
                f"got {self.delta_dims}"
            )
        if len(self.cameras) != 2 or not all(self.cameras):
            raise ValueError("observation.cameras must name two cameras: <exterior>,<wrist>")
        if not self.asset_id or "/" in self.asset_id or self.asset_id.startswith("."):
            raise ValueError(f"asset_id must be a plain folder name, got {self.asset_id!r}")

    @classmethod
    def from_config(cls, config: Mapping) -> Spec:
        """Build from a parsed ``agent.yaml`` (the dict that ``Brain.setup`` receives)."""
        action_dim = int(config["action_dim"])
        state_dim = int(config.get("state_dim", action_dim))
        observation = config.get("observation")
        raw = observation.get("cameras") if isinstance(observation, Mapping) else None
        cameras = tuple(name.strip() for name in str(raw).split(",") if name.strip()) if raw else DEFAULT_CAMERAS
        return cls(
            horizon=int(config["horizon"]),
            action_dim=action_dim,
            state_dim=state_dim,
            delta_dims=int(config.get("delta_dims", min(action_dim, state_dim) - 1)),
            cameras=cameras,  # type: ignore[arg-type]
            asset_id=str(config.get("asset_id", DEFAULT_ASSET_ID)),
            lora=bool(config.get("lora", False)),
        )

    @classmethod
    def from_agent_yaml(cls, path: str | Path) -> Spec:
        """Read ``agent.yaml`` with brain-comm's reader (PyYAML as a fallback)."""
        text = Path(path).read_text(encoding="utf-8")
        try:
            from brain_comm.yaml_min import load_yaml
        except ImportError:
            try:
                import yaml
            except ImportError:
                raise SystemExit("reading agent.yaml needs brain-comm: pip install brain-comm") from None
            return cls.from_config(yaml.safe_load(text))
        return cls.from_config(load_yaml(text))

    def replace(self, **changes) -> Spec:
        return dataclasses.replace(self, **changes)

    @property
    def delta_mask(self) -> tuple[bool, ...]:
        """True for each leading action dim that is predicted as a difference from the state."""
        return (True,) * self.delta_dims


# --- transforms ---------------------------------------------------------------------------------------
# Plain callables on dicts, the shape OpenPI's transform groups expect. numpy only.


@dataclasses.dataclass(frozen=True)
class DatasetRepack:
    """Turn one LeRobot sample into the keys of OpenPI's ``DroidInputs``.

    Used while training only. At inference the brain already sends these keys.
    """

    cameras: tuple[str, str]

    def __call__(self, data: dict) -> dict:
        state = np.asarray(data["observation.state"], dtype=np.float32)
        out = {
            "observation/exterior_image_1_left": data[f"observation.images.{self.cameras[0]}"],
            "observation/wrist_image_left": data[f"observation.images.{self.cameras[1]}"],
            "observation/joint_position": state[..., :-1],
            "observation/gripper_position": state[..., -1:],
        }
        if "action" in data:
            out["actions"] = data["action"]
        if "prompt" in data:
            out["prompt"] = data["prompt"]
        return out


@dataclasses.dataclass(frozen=True)
class DeltaActions:
    """Absolute targets to differences from the current state (training side).

    Same behaviour as ``openpi.transforms.DeltaActions`` for a mask of leading
    ``True`` values; ``tests/test_spec.py`` checks the two agree.
    """

    mask: tuple[bool, ...]

    def __call__(self, data: dict) -> dict:
        if "actions" not in data or not self.mask:
            return data
        state, actions = np.asarray(data["state"]), np.array(data["actions"], dtype=np.float32)
        dims = len(self.mask)
        actions[..., :dims] -= np.expand_dims(np.where(self.mask, state[..., :dims], 0), axis=-2)
        return {**data, "actions": actions}


@dataclasses.dataclass(frozen=True)
class AbsoluteActions:
    """Differences back to absolute targets (inference side); the inverse of :class:`DeltaActions`."""

    mask: tuple[bool, ...]

    def __call__(self, data: dict) -> dict:
        if "actions" not in data or not self.mask:
            return data
        state, actions = np.asarray(data["state"]), np.array(data["actions"], dtype=np.float32)
        dims = len(self.mask)
        actions[..., :dims] += np.expand_dims(np.where(self.mask, state[..., :dims], 0), axis=-2)
        return {**data, "actions": actions}


@dataclasses.dataclass(frozen=True)
class ActionSlice:
    """Keep the first ``action_dim`` of the model's 32-wide action."""

    action_dim: int

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][..., : self.action_dim])}


def action_windows(actions: np.ndarray, horizon: int) -> np.ndarray:
    """Action chunk that starts at every step of one episode, shape [T, horizon, D].

    A chunk that runs past the end repeats the last action, as LeRobot does when a
    requested timestamp is beyond the episode.
    """
    steps = actions.shape[0]
    index = np.minimum(np.arange(steps)[:, None] + np.arange(horizon)[None, :], steps - 1)
    return actions[index]


# --- OpenPI config ------------------------------------------------------------------------------------


def build_train_config(
    spec: Spec,
    *,
    dataset: str | None = None,
    exp_name: str = "inference",
    assets_base_dir: str = "./assets",
    checkpoint_base_dir: str = "./checkpoints",
    **overrides,
):
    """OpenPI ``TrainConfig`` for this spec.

    Without ``dataset`` the config is what inference needs: ``create_trained_policy`` reads
    the transforms and the norm stats of ``asset_id`` from it. With ``dataset`` (a LeRobot
    repo id) it also repacks LeRobot samples and reads the action chunk from ``action``.
    ``overrides`` go to ``TrainConfig`` (steps, batch size, learning rate, weight loader).
    """
    import openpi.models.pi0_config as pi0_config
    import openpi.policies.droid_policy as droid_policy
    import openpi.transforms as transforms
    from openpi.models.model import ModelType
    from openpi.training.config import AssetsConfig, DataConfig, SimpleDataConfig, TrainConfig

    lora = {"paligemma_variant": "gemma_2b_lora", "action_expert_variant": "gemma_300m_lora"} if spec.lora else {}
    model = pi0_config.Pi0Config(action_horizon=spec.horizon, pi05=True, **lora)

    delta, absolute = DeltaActions(spec.delta_mask), AbsoluteActions(spec.delta_mask)

    def data_transforms(_model):
        return transforms.Group(
            inputs=[droid_policy.DroidInputs(model_type=ModelType.PI05), delta],
            outputs=[absolute, ActionSlice(spec.action_dim)],
        )

    base = DataConfig(prompt_from_task=True)
    data_args: dict = {}
    if dataset is not None:
        base = dataclasses.replace(
            base,
            repack_transforms=transforms.Group(inputs=[DatasetRepack(spec.cameras)]),
            action_sequence_keys=("action",),
        )
        data_args["repo_id"] = dataset

    settings: dict = {"ema_decay": 0.99, "wandb_enabled": False}
    if spec.lora:
        settings.update(freeze_filter=model.get_freeze_filter(), ema_decay=None)
    settings.update(overrides)
    return TrainConfig(
        name=CONFIG_NAME,
        exp_name=exp_name,
        model=model,
        data=SimpleDataConfig(
            assets=AssetsConfig(asset_id=spec.asset_id),
            data_transforms=data_transforms,
            base_config=base,
            **data_args,
        ),
        assets_base_dir=assets_base_dir,
        checkpoint_base_dir=checkpoint_base_dir,
        **settings,
    )


def camera_keys(spec: Spec) -> Sequence[str]:
    """LeRobot feature names of the two cameras the model reads."""
    return tuple(f"observation.images.{name}" for name in spec.cameras)
