# Copyright (c) 2026, Nepher Robotics
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Dataset handling and the training command line. No GPU, no OpenPI, no network."""

from __future__ import annotations

import io
import json
import shutil
import sys
import tarfile
import types
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "brain"))
sys.path.insert(0, str(ROOT / "train"))

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

import data  # noqa: E402
import spec  # noqa: E402
import ud_train  # noqa: E402

CAMERAS = ("cam_exterior_left", "cam_exterior_right", "cam_wrist", "cam_front")
STEPS = 6


def make_dataset(root: Path, episodes: int = 3, *, version: str = "v2.1", state_dim: int = 8,
                 cameras: tuple[str, ...] = CAMERAS) -> Path:
    """A tiny LeRobot dataset with the layout of franka-tabletop-v0-2294 (videos are empty files)."""
    features = {
        "observation.state": {"dtype": "float32", "shape": [state_dim]},
        "action": {"dtype": "float32", "shape": [8]},
        "timestamp": {"dtype": "float32", "shape": [1]},
    }
    for name in cameras:
        features[f"observation.images.{name}"] = {"dtype": "video", "shape": [180, 320, 3]}
    info = {
        "codebase_version": version, "robot_type": "franka_2f85", "total_episodes": episodes,
        "total_frames": episodes * STEPS, "total_tasks": 1, "chunks_size": 2, "fps": 15,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features,
    }
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps(info))
    (root / "meta" / "tasks.jsonl").write_text('{"task_index": 0, "task": "pick"}\n')
    rng = np.random.default_rng(0)
    for index in range(episodes):
        chunk = index // 2
        table = pa.table(
            {
                "observation.state": pa.array(rng.normal(size=(STEPS, state_dim)).astype(np.float32).tolist(),
                                              type=pa.list_(pa.float32())),
                "action": pa.array(rng.normal(size=(STEPS, 8)).astype(np.float32).tolist(),
                                   type=pa.list_(pa.float32())),
                "task_index": pa.array([0] * STEPS, type=pa.int64()),
            }
        )
        path = root / info["data_path"].format(episode_chunk=chunk, episode_index=index)
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path)
        for name in cameras:
            video = root / info["video_path"].format(episode_chunk=chunk, video_key=f"observation.images.{name}",
                                                     episode_index=index)
            video.parent.mkdir(parents=True, exist_ok=True)
            video.write_bytes(b"")
    return root


def zip_folder(folder: Path, archive: Path, prefix: str = "") -> Path:
    with zipfile.ZipFile(archive, "w") as zf:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                zf.write(path, prefix + path.relative_to(folder).as_posix())
    return archive


# --- validation ---------------------------------------------------------------------------------------


def test_a_matching_dataset_passes(tmp_path):
    summary = data.validate(make_dataset(tmp_path / "ds"), spec.Spec())
    assert summary == {"episodes": 3, "frames": 18, "fps": 15, "tasks": 1, "robot_type": "franka_2f85"}


def test_each_mismatch_is_named(tmp_path):
    root = make_dataset(tmp_path / "ds", version="v3.0", state_dim=7)
    with pytest.raises(data.DatasetError) as err:
        data.validate(root, spec.Spec(cameras=("cam_exterior_left", "no_such_camera")))
    text = str(err.value)
    assert "v3.0" in text
    assert "observation.state has shape [7]" in text and "state_dim" in text
    assert "no_such_camera" in text and "observation.cameras" in text


def test_missing_video_is_reported(tmp_path):
    root = make_dataset(tmp_path / "ds")
    (root / "videos/chunk-000/observation.images.cam_wrist/episode_000001.mp4").unlink()
    with pytest.raises(data.DatasetError, match="1 file"):
        data.validate(root, spec.Spec())


# --- archives -----------------------------------------------------------------------------------------


def test_zip_with_no_wrapper_folder_unpacks_and_is_found(tmp_path):
    archive = zip_folder(make_dataset(tmp_path / "src"), tmp_path / "ds.zip")
    target = data.safe_extract(archive, tmp_path / "out" / "ds")
    assert (target / data.COMPLETE_MARKER).is_file()
    assert data.find_dataset_root(target) == target
    assert not (tmp_path / "out" / "ds.partial").exists()


def test_zip_with_a_wrapper_folder_is_found(tmp_path):
    archive = zip_folder(make_dataset(tmp_path / "src"), tmp_path / "ds.zip", prefix="inner/")
    target = data.safe_extract(archive, tmp_path / "out" / "ds")
    assert data.find_dataset_root(target) == target / "inner"


@pytest.mark.parametrize(
    "name",
    [
        "../evil.txt",
        "/abs/evil.txt",
        "a/../../evil.txt",
        "C:/evil.txt",
        # Python's zipfile turns a backslash into a slash on Windows, so only Linux and macOS can see it.
        pytest.param("a\\b.txt", marks=pytest.mark.skipif(sys.platform == "win32", reason="zipfile rewrites it")),
    ],
)
def test_unsafe_zip_entries_are_refused(tmp_path, name):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("meta/info.json", "{}")
        zf.writestr(name, "x")
    with pytest.raises(data.DatasetError, match="unsafe"):
        data.safe_extract(archive, tmp_path / "out")
    assert not (tmp_path / "out").exists() and not (tmp_path / "out.partial").exists()
    assert not (tmp_path / "evil.txt").exists()


def test_zip_symlink_is_refused(tmp_path):
    archive = tmp_path / "link.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        info = zipfile.ZipInfo("link")
        info.external_attr = (0o120777) << 16
        zf.writestr(info, "/etc/passwd")
    with pytest.raises(data.DatasetError, match="symbolic link"):
        data.safe_extract(archive, tmp_path / "out")


def test_tar_gz_unpacks_and_refuses_links(tmp_path):
    source = make_dataset(tmp_path / "src")
    good = tmp_path / "ds.tar.gz"
    with tarfile.open(good, "w:gz") as tf:
        tf.add(source, arcname=".")
    target = data.safe_extract(good, tmp_path / "out" / "ds")
    assert (target / "meta" / "info.json").is_file()

    bad = tmp_path / "bad.tar"
    with tarfile.open(bad, "w") as tf:
        entry = tarfile.TarInfo("link")
        entry.type = tarfile.SYMTYPE
        entry.linkname = "/etc/passwd"
        tf.addfile(entry)
        payload = tarfile.TarInfo("ok.txt")
        payload.size = 1
        tf.addfile(payload, io.BytesIO(b"x"))
    with pytest.raises(data.DatasetError, match="links"):
        data.safe_extract(bad, tmp_path / "out2")


# --- prepare ------------------------------------------------------------------------------------------


def test_prepare_from_a_zip_is_idempotent(tmp_path):
    archive = zip_folder(make_dataset(tmp_path / "src"), tmp_path / "my-set.zip")
    home = tmp_path / "home"
    first = data.prepare(str(archive), spec.Spec(), home=home)
    assert first.repo_id == "my-set" and first.root == home / "datasets" / "my-set"
    assert first.archive_sha256 == data.sha256_file(archive)
    marker = first.root / data.COMPLETE_MARKER
    stamp = marker.stat().st_mtime_ns
    second = data.prepare(str(archive), spec.Spec(), home=home)
    assert second == first and marker.stat().st_mtime_ns == stamp  # not unpacked again


def test_prepare_checks_the_archive_hash(tmp_path):
    archive = zip_folder(make_dataset(tmp_path / "src"), tmp_path / "ds.zip")
    with pytest.raises(data.DatasetError, match="sha256 mismatch"):
        data.prepare(str(archive), spec.Spec(), home=tmp_path / "home", sha256="0" * 64)


def test_prepare_from_a_folder_uses_it_in_place(tmp_path):
    folder = make_dataset(tmp_path / "mine")
    prepared = data.prepare(str(folder), spec.Spec(), home=tmp_path / "home")
    assert prepared.repo_id == "mine" and Path(prepared.lerobot_home) == tmp_path.resolve()
    assert prepared.root == folder.resolve()


def test_prepared_round_trips_through_json(tmp_path):
    prepared = data.prepare(str(make_dataset(tmp_path / "mine")), spec.Spec(), home=tmp_path / "home")
    prepared.save(tmp_path / "runs" / "dataset.json")
    assert data.Prepared.load(tmp_path / "runs" / "dataset.json") == prepared
    with pytest.raises(data.DatasetError, match="prepare"):
        data.Prepared.load(tmp_path / "nothing.json")


def test_unknown_sources_have_clear_errors(tmp_path):
    with pytest.raises(data.DatasetError, match="no such file"):
        data.prepare(str(tmp_path / "missing.zip"), spec.Spec(), home=tmp_path)
    with pytest.raises(data.DatasetError, match="not installed"):
        data.prepare("some-dataset-id", spec.Spec(), home=tmp_path, udcli="udcli-that-does-not-exist")
    with pytest.raises(data.DatasetError, match="hf:<org>/<name>"):
        data.prepare("hf:nonsense", spec.Spec(), home=tmp_path)


# --- the command line ---------------------------------------------------------------------------------


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A scratch copy of the template's top level, with the command line pointed at it."""
    base = tmp_path / "repo"
    (base / "weights" / "params").mkdir(parents=True)
    (base / "weights" / "params" / "_METADATA").write_text("old")
    (base / "weights" / "assets" / "droid").mkdir(parents=True)
    (base / "weights" / "assets" / "droid" / "norm_stats.json").write_text("{}")
    shutil.copy(ROOT / "agent.yaml", base / "agent.yaml")
    runs = base / "train" / "runs"
    monkeypatch.setattr(ud_train, "REPO", base)
    monkeypatch.setattr(ud_train, "RUNS", runs)
    monkeypatch.setattr(ud_train, "DATASET_FILE", runs / "dataset.json")
    monkeypatch.setattr(ud_train, "LAST_RUN", runs / "last.json")
    monkeypatch.setenv("UNIDROID_HOME", str(tmp_path / "home"))
    return base


def test_prepare_command_records_the_dataset(repo, tmp_path, capsys):
    archive = zip_folder(make_dataset(tmp_path / "src"), tmp_path / "franka-set.zip")
    assert ud_train.main(["prepare", str(archive)]) == 0
    assert "ready: franka-set (3 episodes" in capsys.readouterr().out
    assert data.Prepared.load(repo / "train" / "runs" / "dataset.json").episodes == 3


def test_prepare_command_reports_problems_and_exits_nonzero(repo, tmp_path, capsys):
    archive = zip_folder(make_dataset(tmp_path / "src", version="v3.0"), tmp_path / "old.zip")
    assert ud_train.main(["prepare", str(archive)]) == 2
    assert "v3.0" in capsys.readouterr().err


def test_stats_reads_parquet_without_video(repo, tmp_path, monkeypatch):
    """Norm stats run on the delta actions the model trains on; OpenPI's RunningStats is stubbed here."""
    class Running:
        def __init__(self):
            self.rows: list[np.ndarray] = []

        def update(self, batch):
            self.rows.append(np.asarray(batch).reshape(-1, batch.shape[-1]))

        def get_statistics(self):
            return {"rows": int(sum(len(r) for r in self.rows))}

    saved = {}
    normalize = types.SimpleNamespace(RunningStats=Running, save=lambda directory, stats: saved.update(dir=directory,
                                                                                                  stats=stats))
    shared = types.ModuleType("openpi.shared")
    shared.normalize = normalize
    monkeypatch.setitem(sys.modules, "openpi", types.ModuleType("openpi"))
    monkeypatch.setitem(sys.modules, "openpi.shared", shared)
    monkeypatch.setitem(sys.modules, "openpi.shared.normalize", normalize)

    archive = zip_folder(make_dataset(tmp_path / "src"), tmp_path / "franka-set.zip")
    assert ud_train.main(["prepare", str(archive)]) == 0
    assert ud_train.main(["stats"]) == 0
    assert saved["dir"] == tmp_path / "home" / "assets" / spec.CONFIG_NAME / "franka-set"
    # 3 episodes x 6 steps: every step is one state row and one action chunk of 15 rows.
    assert saved["stats"]["state"]["rows"] == 18
    assert saved["stats"]["actions"]["rows"] == 18 * 15


def test_agent_yaml_edit_keeps_everything_else(tmp_path):
    text = (ROOT / "agent.yaml").read_bytes()
    path = tmp_path / "agent.yaml"
    path.write_bytes(text)
    ud_train._set_agent_keys(path, {"asset_id": "my-set", "lora": True, "extra": 3})
    edited = path.read_bytes().decode()
    assert "asset_id: my-set\r\n" in edited and "lora: true\r\n" in edited and "extra: 3\r\n" in edited
    assert edited.count("\r\n") == edited.count("\n")
    assert "weights:\r\n  assets/droid/norm_stats.json: 57ce" in edited
    from brain_comm.yaml_min import load_yaml

    parsed = load_yaml(edited)
    assert parsed["asset_id"] == "my-set" and parsed["lora"] is True and parsed["horizon"] == 15


def test_export_moves_old_weights_aside_and_updates_agent_yaml(repo, tmp_path):
    ckpt = tmp_path / "home" / "checkpoints" / spec.CONFIG_NAME / "exp1"
    for step in ("50", "100"):
        (ckpt / step / "params").mkdir(parents=True)
        (ckpt / step / "params" / "_METADATA").write_text(f"step {step}")
        (ckpt / step / "assets" / "franka-set").mkdir(parents=True)
        (ckpt / step / "assets" / "franka-set" / "norm_stats.json").write_text("{}")
    manifest = {"exp_name": "exp1", "asset_id": "franka-set", "lora": True, "checkpoint_dir": str(ckpt)}
    (repo / "train" / "runs").mkdir(parents=True)
    (repo / "train" / "runs" / "last.json").write_text(json.dumps(manifest))

    assert ud_train.main(["export", "--no-check"]) == 0

    assert (repo / "weights" / "params" / "_METADATA").read_text() == "step 100"
    assert (repo / "weights" / "assets" / "franka-set" / "norm_stats.json").is_file()
    assert not (repo / "weights" / "assets" / "droid").exists()
    backups = list((tmp_path / "home" / "backups").iterdir())
    assert len(backups) == 1 and (backups[0] / "params" / "_METADATA").read_text() == "old"
    parsed = spec.Spec.from_agent_yaml(repo / "agent.yaml")
    assert parsed.asset_id == "franka-set" and parsed.lora
    assert json.loads((repo / "train" / "runs" / "last.json").read_text())["exported_step"] == "100"


def test_export_without_a_run_explains_itself(repo):
    with pytest.raises(SystemExit, match="fit"):
        ud_train.main(["export"])
