#!/usr/bin/env python3
# Copyright (c) 2026, Nepher Robotics
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fine-tune pi0.5 on a LeRobot dataset and turn the result into ``weights/``.

    python train/ud_train.py prepare <dataset id | file.zip | folder | hf:org/name>
    python train/ud_train.py stats
    python train/ud_train.py fit --preset smoke        # a few minutes: proves the pipeline works
    python train/ud_train.py fit --preset lora         # a real run
    python train/ud_train.py export                    # copy into weights/, then hash and check

The robot interface (cameras, dims, delta mask) is read from ``agent.yaml`` through ``brain/spec.py``, the
same code the brain uses at inference. Datasets, norm stats and checkpoints live in ``$UNIDROID_HOME``
(default ``~/.cache/unidroid``), outside the repository. See ``train/README.md``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "train" / "runs"
DATASET_FILE = RUNS / "dataset.json"
LAST_RUN = RUNS / "last.json"

sys.path.insert(0, str(REPO / "brain"))
sys.path.insert(0, str(REPO / "train"))

import data  # noqa: E402
import numpy as np  # noqa: E402
import spec as robot  # noqa: E402

# Settings of each preset. Any of them can be overridden on the command line.
PRESETS = {
    "smoke": {"lora": True, "steps": 100, "batch_size": 4, "save_interval": 100, "log_interval": 10},
    "lora": {"lora": True, "steps": 20_000, "batch_size": 16, "save_interval": 2_000, "log_interval": 100},
    "full": {"lora": False, "steps": 30_000, "batch_size": 32, "save_interval": 2_000, "log_interval": 100},
}


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-.") or "dataset"


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _paths(asset_id: str) -> dict[str, Path]:
    home = data.home_dir()
    return {
        "assets": home / "assets",
        "checkpoints": home / "checkpoints",
        "stats": home / "assets" / robot.CONFIG_NAME / asset_id / "norm_stats.json",
    }


# --- prepare ------------------------------------------------------------------------------------------


def cmd_prepare(args: argparse.Namespace) -> int:
    spec = robot.Spec.from_agent_yaml(REPO / "agent.yaml")
    prepared = data.prepare(args.source, spec, sha256=args.sha256, udcli=args.udcli)
    prepared.save(DATASET_FILE)
    print(
        f"ready: {prepared.repo_id} ({prepared.episodes} episodes, {prepared.frames} frames, {prepared.fps} fps, "
        f"{prepared.tasks} tasks)\n  folder: {prepared.root}\n  next: python train/ud_train.py stats"
    )
    return 0


# --- stats --------------------------------------------------------------------------------------------


def cmd_stats(args: argparse.Namespace) -> int:
    """Norm stats from the parquet files alone: the same numbers as OpenPI's script, without decoding video."""
    import pyarrow.parquet as pq
    from openpi.shared import normalize

    prepared = data.Prepared.load(DATASET_FILE)
    asset_id = args.asset_id or _slug(prepared.name)
    spec = robot.Spec.from_agent_yaml(REPO / "agent.yaml").replace(asset_id=asset_id)
    files = sorted((prepared.root / "data").glob("chunk-*/episode_*.parquet"))
    if not files:
        raise SystemExit(f"no parquet files under {prepared.root / 'data'}")
    if args.max_episodes and args.max_episodes < len(files):
        files = [files[i] for i in np.linspace(0, len(files) - 1, args.max_episodes).astype(int)]

    delta = robot.DeltaActions(spec.delta_mask)
    running = {"state": normalize.RunningStats(), "actions": normalize.RunningStats()}
    for count, path in enumerate(files, 1):
        table = pq.read_table(path, columns=["observation.state", "action"])
        state = np.stack(table.column("observation.state").to_numpy(zero_copy_only=False)).astype(np.float32)
        action = np.stack(table.column("action").to_numpy(zero_copy_only=False)).astype(np.float32)
        chunks = delta({"state": state, "actions": robot.action_windows(action, spec.horizon)})["actions"]
        running["state"].update(state)
        running["actions"].update(chunks)
        if count % 200 == 0:
            print(f"read {count}/{len(files)} episodes", file=sys.stderr)

    out = _paths(asset_id)["stats"]
    normalize.save(out.parent, {key: stat.get_statistics() for key, stat in running.items()})
    print(f"norm stats from {len(files)} episodes -> {out}\n  next: python train/ud_train.py fit --preset smoke")
    return 0


# --- fit ----------------------------------------------------------------------------------------------


def _openpi_train_script():
    try:
        import openpi
    except ImportError:
        raise SystemExit(
            "OpenPI is not installed. Clone https://github.com/Physical-Intelligence/openpi, run `uv sync` there, "
            "and use its Python environment (see train/README.md)."
        ) from None
    root = Path(os.environ.get("OPENPI_DIR") or Path(openpi.__file__).resolve().parents[2])
    script = root / "scripts" / "train.py"
    if not script.is_file():
        raise SystemExit(f"{script} not found. Set OPENPI_DIR to your OpenPI clone.")
    module_spec = importlib.util.spec_from_file_location("openpi_train_script", script)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module, root


def _git_head(path: Path) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return out.stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def cmd_fit(args: argparse.Namespace) -> int:
    prepared = data.Prepared.load(DATASET_FILE)
    preset = dict(PRESETS[args.preset])
    for key in ("steps", "batch_size"):
        if getattr(args, key) is not None:
            preset[key] = getattr(args, key)
    if args.lora is not None:
        preset["lora"] = args.lora
    asset_id = args.asset_id or _slug(prepared.name)
    spec = robot.Spec.from_agent_yaml(REPO / "agent.yaml").replace(asset_id=asset_id, lora=bool(preset["lora"]))
    paths = _paths(asset_id)
    if not paths["stats"].is_file():
        raise SystemExit(f"no norm stats at {paths['stats']}: run `python train/ud_train.py stats` first")
    init = Path(args.init) if args.init else REPO / "weights" / "params"
    if not (init / "_METADATA").is_file():
        raise SystemExit(f"{init} is not a checkpoint (no _METADATA). Run scripts/fetch_weights.sh or pass --init.")
    exp_name = args.exp_name or f"{_slug(prepared.name)}-{args.preset}-{_now()}"

    # LeRobot reads this when it is first imported, which happens inside OpenPI.
    os.environ["HF_LEROBOT_HOME"] = prepared.lerobot_home
    from openpi.training import optimizer, weight_loaders

    steps, lr = int(preset["steps"]), args.lr
    config = robot.build_train_config(
        spec,
        dataset=prepared.repo_id,
        exp_name=exp_name,
        assets_base_dir=str(paths["assets"]),
        checkpoint_base_dir=str(paths["checkpoints"]),
        weight_loader=weight_loaders.CheckpointWeightLoader(str(init)),
        lr_schedule=optimizer.CosineDecaySchedule(
            warmup_steps=min(500, max(1, steps // 10)), peak_lr=lr, decay_steps=steps, decay_lr=lr / 10
        ),
        num_train_steps=steps,
        batch_size=int(preset["batch_size"]),
        save_interval=int(preset["save_interval"]),
        log_interval=int(preset["log_interval"]),
        keep_period=None,
        seed=args.seed,
        num_workers=args.num_workers,
        fsdp_devices=args.fsdp_devices,
        wandb_enabled=args.wandb,
        overwrite=args.overwrite,
        resume=args.resume,
    )
    train_module, openpi_root = _openpi_train_script()
    manifest = {
        "exp_name": exp_name,
        "preset": args.preset,
        "status": "started",
        "started": _now(),
        "dataset": {
            "repo_id": prepared.repo_id,
            "source": prepared.source,
            "archive_sha256": prepared.archive_sha256,
            "episodes": prepared.episodes,
        },
        "asset_id": asset_id,
        "lora": spec.lora,
        "steps": steps,
        "batch_size": config.batch_size,
        "peak_lr": lr,
        "seed": args.seed,
        "init": str(init),
        "openpi_commit": _git_head(openpi_root),
        "checkpoint_dir": str(config.checkpoint_dir),
        "exported": None,
    }
    print(f"{args.preset}: {steps} steps, batch {config.batch_size}, lora={spec.lora}, asset_id={asset_id}")
    print(f"checkpoints: {config.checkpoint_dir}")
    if args.dry_run:
        print("dry run: the config builds; nothing was trained")
        return 0
    _write_json(LAST_RUN, manifest)
    train_module.main(config)
    manifest.update(status="finished", finished=_now())
    _write_json(LAST_RUN, manifest)
    print("done. next: python train/ud_train.py export")
    return 0


# --- export -------------------------------------------------------------------------------------------


def _latest_step(checkpoint_dir: Path) -> Path:
    steps = [p for p in checkpoint_dir.iterdir() if p.is_dir() and p.name.isdigit()] if checkpoint_dir.is_dir() else []
    if not steps:
        raise SystemExit(f"no checkpoint steps under {checkpoint_dir}")
    return max(steps, key=lambda p: int(p.name))


def _set_agent_keys(path: Path, values: dict[str, object]) -> None:
    """Set top-level scalar keys in agent.yaml, leaving every other line as it is."""
    raw = path.read_bytes().decode("utf-8")
    newline = "\r\n" if "\r\n" in raw else "\n"
    lines = raw.splitlines()
    for key, value in values.items():
        text = f"{key}: {str(value).lower() if isinstance(value, bool) else value}"
        index = next((i for i, line in enumerate(lines) if re.match(rf"^{re.escape(key)}\s*:", line)), None)
        if index is not None:
            lines[index] = text
        else:
            anchor = next((i for i, line in enumerate(lines) if line.startswith("action_dim:")), len(lines) - 1)
            lines.insert(anchor + 1, text)
    path.write_bytes((newline.join(lines) + newline).encode("utf-8"))


def _run_tool(command: list[str], hint: str) -> None:
    if shutil.which(command[0]) is None:
        print(f"skipped: {command[0]} is not installed. Run `{hint}` yourself.")
        return
    print("+ " + " ".join(command))
    subprocess.run(command, check=True)


def cmd_export(args: argparse.Namespace) -> int:
    if not LAST_RUN.is_file():
        raise SystemExit("no training run recorded: run `python train/ud_train.py fit` first")
    manifest = _read_json(LAST_RUN)
    asset_id = manifest["asset_id"]
    step_dir = Path(args.checkpoint) if args.checkpoint else _latest_step(Path(manifest["checkpoint_dir"]))
    params, assets = step_dir / "params", step_dir / "assets" / asset_id
    for needed in (params / "_METADATA", assets / "norm_stats.json"):
        if not needed.is_file():
            raise SystemExit(f"{needed} is missing: {step_dir} is not a finished checkpoint")

    weights = REPO / "weights"
    backup = data.home_dir() / "backups" / _now()
    for old in (weights / "params", weights / "assets"):
        if old.exists():
            backup.mkdir(parents=True, exist_ok=True)
            shutil.move(str(old), str(backup / old.name))
    if backup.exists():
        print(f"previous weights moved to {backup} (use --init there to train from them again)")
    weights.mkdir(exist_ok=True)
    shutil.copytree(params, weights / "params")
    shutil.copytree(assets, weights / "assets" / asset_id)
    _set_agent_keys(REPO / "agent.yaml", {"asset_id": asset_id, "lora": manifest["lora"]})
    manifest.update(exported=_now(), exported_step=step_dir.name)
    _write_json(LAST_RUN, manifest)
    print(f"weights/ now holds step {step_dir.name} of {manifest['exp_name']} (asset_id={asset_id})")

    if not args.no_check:
        _run_tool(["udcli", "submission", "hash", "--path", str(REPO)], "udcli submission hash --path .")
        _run_tool(["brain-comm", "check", "--submission", str(REPO)], "brain-comm check --submission .")
    return 0


# --- command line -------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--home", help="base folder for datasets and checkpoints (default: $UNIDROID_HOME or ~/.cache/unidroid)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", help="fetch, unpack and validate a dataset")
    p.add_argument("source", help="Unidroid dataset id, .zip/.tar/.tar.gz archive, folder, or hf:org/name")
    p.add_argument("--sha256", help="expected sha256 of a local archive")
    p.add_argument("--udcli", default="udcli", help="Unidroid CLI executable")
    p.set_defaults(run=cmd_prepare)

    p = sub.add_parser("stats", help="compute normalization stats for the prepared dataset")
    p.add_argument("--asset-id", help="folder under weights/assets (default: the dataset name)")
    p.add_argument("--max-episodes", type=int, help="use an evenly spaced subset of the episodes")
    p.set_defaults(run=cmd_stats)

    p = sub.add_parser("fit", help="fine-tune with OpenPI")
    p.add_argument("--preset", choices=sorted(PRESETS), default="smoke")
    p.add_argument("--init", help="checkpoint params folder to start from (default: weights/params)")
    p.add_argument("--asset-id", help="must match the one used for `stats` (default: the dataset name)")
    p.add_argument("--exp-name")
    p.add_argument("--steps", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--lr", type=float, default=5e-5, help="peak learning rate")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--fsdp-devices", type=int, default=1, help="shard the model over this many GPUs")
    p.add_argument("--lora", action=argparse.BooleanOptionalAction, default=None, help="override the preset")
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="build the config and stop")
    p.set_defaults(run=cmd_fit)

    p = sub.add_parser("export", help="copy the trained checkpoint into weights/ and hash it")
    p.add_argument("--checkpoint", help="a step folder to export (default: the last step of the last run)")
    p.add_argument("--no-check", action="store_true", help="skip `udcli submission hash` and `brain-comm check`")
    p.set_defaults(run=cmd_export)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.home:
        os.environ["UNIDROID_HOME"] = args.home
    try:
        return args.run(args)
    except data.DatasetError as exc:
        print("error:\n  " + "\n  ".join(exc.problems), file=sys.stderr)
        return 2
    except subprocess.CalledProcessError as exc:
        print(f"error: `{' '.join(map(str, exc.cmd))}` failed with exit code {exc.returncode}", file=sys.stderr)
        return exc.returncode or 1


if __name__ == "__main__":
    sys.exit(main())
