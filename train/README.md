# Training

Fine-tune pi0.5 on a dataset, then submit the result. Evaluation does not run this directory; it is uploaded with
your submission as a record of how the weights were made.

```bash
python train/ud_train.py prepare franka-tabletop-v0-2294     # or ./file.zip, ./folder, hf:org/name
python train/ud_train.py stats
python train/ud_train.py fit --preset smoke                  # a few minutes: proves the pipeline works
python train/ud_train.py fit --preset lora                   # a real run
python train/ud_train.py export                              # into weights/, then hash and check
```

Then `udcli submission check` and `udcli submission submit` as in the project README.

## Set up

You need a GPU machine and [OpenPI](https://github.com/Physical-Intelligence/openpi) installed from source, because
training uses its `scripts/train.py`:

```bash
git clone https://github.com/Physical-Intelligence/openpi && cd openpi
GIT_LFS_SKIP_SMUDGE=1 uv sync
source .venv/bin/activate
pip install brain-comm unidroid-cli        # agent.yaml reader, hashing and checks, dataset download
```

Run the commands above from this project's folder inside that environment. If OpenPI is not an editable install,
set `OPENPI_DIR` to the clone. `scripts/fetch_weights.sh` puts the released `pi05_droid_jointpos` checkpoint in
`weights/`; `fit` starts from `weights/params` (or `--init <params folder>`).

Datasets, norm stats and checkpoints go to `$UNIDROID_HOME` (default `~/.cache/unidroid`), never into this repository.

## Datasets

`prepare` accepts anything in **LeRobot v2.x** format (`meta/`, `data/`, `videos/`; v2.1 is what OpenPI reads):

| Source | Example |
|---|---|
| Unidroid dataset you bought | `prepare franka-tabletop-v0-2294` (runs `udcli dataset download --extract`) |
| Archive you downloaded | `prepare ~/Downloads/franka-tabletop-v0-2294.zip` (`.zip`, `.tar`, `.tar.gz`) |
| Folder | `prepare /data/my-dataset` (used in place) |
| Hugging Face | `prepare hf:org/name` |

`prepare` checks the archive sha256 when you pass `--sha256`, unpacks safely (nothing can land outside the target
folder, links are refused), skips work already done, and then checks the dataset against `agent.yaml`: LeRobot
version, state and action widths, the two cameras, task text, and that every episode has its parquet and video files.
Each mismatch says which `agent.yaml` field to change. The result is recorded in `train/runs/dataset.json`.

Public datasets such as DROID are published in RLDS form; convert them to LeRobot v2.1 first. The released
checkpoint was already trained on DROID, so the data that moves your score is data from your own task or robot.

## What a run does

- **`stats`** computes normalization statistics for the actions the model trains on (joint differences, absolute
  gripper) straight from the parquet files, without decoding video. `--max-episodes N` uses an evenly spaced subset.
- **`fit`** builds one OpenPI `TrainConfig` from `agent.yaml` (`brain/spec.py`) and runs OpenPI's trainer from the
  checkpoint in `weights/params`.

  | Preset | Method | Steps | Batch | Use |
  |---|---|---|---|---|
  | `smoke` | LoRA | 100 | 4 | Check that everything runs |
  | `lora` | LoRA | 20,000 | 16 | Single GPU; OpenPI's README lists about 22 GB or more |
  | `full` | all weights | 30,000 | 32 | About 70 GB or more, or shard with `--fsdp-devices N` |

  Override with `--steps`, `--batch-size`, `--lr`, `--seed`, `--lora/--no-lora`, `--resume`, `--wandb`.
  `--dry-run` builds the config and stops.
- **`export`** copies `params/` and the norm stats of the last step into `weights/`, moves the previous `weights/`
  to `$UNIDROID_HOME/backups/`, sets `asset_id` and `lora` in `agent.yaml`, and runs `udcli submission hash` and
  `brain-comm check`. Use `--checkpoint <step folder>` for another step, `--no-check` to skip the two tools.

`train/runs/last.json` records the dataset (id and archive sha256), preset, seed, steps and OpenPI commit of the last
run. The two files in `train/runs/` contain local paths; delete them before submitting if you prefer not to share them.

## One spec for training and inference

`agent.yaml` is the only place the robot interface is written, and `brain/spec.py` turns it into the OpenPI config
for both `fit` and `brain/policy.py`. A model therefore cannot be trained with transforms that differ from the ones it
is served with.

| Key | Meaning | This template |
|---|---|---|
| `horizon`, `action_dim` | Steps per chunk, width of one command (gripper last) | 15, 8 |
| `observation.cameras` | `<exterior>,<wrist>`; also the LeRobot keys `observation.images.<name>` | `cam_exterior_left,cam_wrist` |
| `state_dim` | Arm joints plus the gripper | 8 |
| `delta_dims` | Leading action dims learned as a difference from the current joints | 7 |
| `asset_id` | Folder in `weights/assets/` with `norm_stats.json` (`export` sets it) | `droid` |
| `lora` | Weights contain LoRA adapters (`export` sets it) | `false` |

Joint targets in the dataset are absolute. Training turns the first `delta_dims` of them into differences from the
current state, and the brain adds the state back. The gripper stays absolute and is snapped at 0.5.

**Another robot:** set `action_dim`, `state_dim`, `delta_dims` and the camera names to match the dataset, then run
`prepare`; it tells you what does not fit. The model keeps the two-camera, joint-position layout of the DROID model.

## Checks and pitfalls

| Symptom | Cause |
|---|---|
| `prepare` says a camera is missing | `observation.cameras` names differ from the dataset's `observation.images.*` |
| Good loss, robot drifts or jerks | Actions treated as absolute and delta in different places; do not edit transforms in only one of train and brain |
| `missing weights/assets/<id>/norm_stats.json` at serve time | `asset_id` in `agent.yaml` is not the folder `export` wrote; run `export` again |
| `brain-comm check` reports a hash mismatch | Weights changed after hashing; run `udcli submission hash --path .` |
| Out of memory in `fit` | Use `--preset lora`, lower `--batch-size`, or `--fsdp-devices` |
| Loading a LoRA fine-tune fails | `lora: true` must be in `agent.yaml` (set by `export`) |

Frames are decoded from compressed video at 180x320 and padded to 224x224 like the simulator frames at inference. Every
camera in the dataset is decoded during training even though only two are used.

Tests: `pytest tests` needs no GPU. They cover the spec, the action transforms, safe unpacking and dataset checks.
