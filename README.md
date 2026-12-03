<div align="center">

<a href="https://unidroid.ai">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Unidroid-AI/.github/main/profile/assets/logo-horizontal-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/Unidroid-AI/.github/main/profile/assets/logo-horizontal-light.svg">
    <img alt="Unidroid" src="https://raw.githubusercontent.com/Unidroid-AI/.github/main/profile/assets/logo-horizontal-light.svg" width="320">
  </picture>
</a>

### template-pi05: submission template for pi0.5

Start here to submit a pi0.5 VLA (OpenPI runtime) to a Unidroid challenge.

[**Website**](https://unidroid.ai) &nbsp;|&nbsp; [**Challenges**](https://unidroid.ai/challenges) &nbsp;|&nbsp; [**Docs**](https://unidroid.ai/docs) &nbsp;|&nbsp; [**Discord**](https://discord.gg/t9bffmszS4) &nbsp;|&nbsp; [**X**](https://x.com/UnidroidAI)

</div>

---

Not tied to a task: it serves any pi0.5 checkpoint. The reference code loads the released `pi05_droid_jointpos`
checkpoint. Train your own weights with the workflow in [`train/README.md`](train/README.md), or copy weights you
trained elsewhere into `weights/`, and submit.

## Quick start

1. **Add weights.** For the released checkpoint run `scripts/fetch_weights.sh`. To fine-tune it on a dataset, follow
   [`train/README.md`](train/README.md): `python train/ud_train.py prepare <dataset>`, `stats`, `fit`, `export`.
   For weights trained elsewhere, replace `weights/params/` and `weights/assets/` and set `asset_id` in `agent.yaml`.
2. **Hash them.**
   ```bash
   udcli submission hash --path .
   ```
3. **Check and run locally.**
   ```bash
   brain-comm check --submission .
   mkdir -p /tmp/brain
   brain-comm serve --submission . --socket-dir /tmp/brain --replicas 1
   ```
4. **Submit** with `udcli submission check`, then `udcli submission submit` (see the [`unidroid-cli`](https://github.com/Unidroid-AI/unidroid-cli) README).

> Don't change the pushed weights after submitting. An unmodified copy of the released weights is rejected; a fine-tune is accepted.

## What you can modify

Everything except the file layout that `udcli submission check` enforces.

| Path | Purpose |
|---|---|
| `brain/policy.py` | Inference: loads the checkpoint, answers each observation |
| `brain/adapt.py` | Observation and action conversion |
| `brain/spec.py` | Robot interface read from `agent.yaml`; builds the OpenPI config for both training and inference |
| `train/` | Training workflow `ud_train.py` and its guide (uploaded, not evaluated) |
| `tests/` | Unit tests (`pytest`) |
| `agent.yaml` | Brain config; `weights:` is rewritten by `udcli submission hash` |
| `weights/` | Checkpoint; Git-ignored, pushed to your Hugging Face repo at submit time |

## Brain details

- `agent.yaml` sets `policy_config` to `pi05_droid_jointpos`, horizon 15.
- The reference policy reads an exterior camera, a wrist camera, arm joints and the gripper. Camera names, joint count and action dimension are robot-specific: change them in `agent.yaml` (keys in `train/README.md`); `brain/adapt.py` holds the image preprocessing.
- OpenPI turns joint-position deltas into absolute joint targets. The gripper closes when its command is above 0.5.
- All envs of a scene go through the model in one pass, padded to 1, 4 or 16 rows and compiled at start, so results don't depend on timing.
- `observation.image_hw` is `126x224`; the simulator resizes frames once on the GPU.
- JAX reserves `max_gpu_mem_gb` (16 GiB) of the GPU, leaving the rest to the simulator.
- Released checkpoint: `gs://openpi-assets-simeval/pi05_droid_jointpos` (also at `gs://openpi-assets/checkpoints/pi05_droid_jointpos`). After download, `weights/params/` and `weights/assets/droid/norm_stats.json` exist.
- Loading requires the pi0.5 runtime from the brain image.
