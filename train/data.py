# Copyright (c) 2026, Nepher Robotics
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Get a LeRobot dataset onto disk and check it fits this brain. Standard library only.

A dataset can come from:

* a Unidroid dataset id (``franka-tabletop-v0-2294``): downloaded with ``udcli dataset download``,
* a local ``.zip``, ``.tar`` or ``.tar.gz`` archive, or an already unpacked folder,
* Hugging Face: ``hf:org/name``.

Everything ends up as a LeRobot v2.x folder (``meta/``, ``data/``, ``videos/``) that OpenPI can load by
``repo_id`` once ``HF_LEROBOT_HOME`` points at the folder that contains it.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "brain"))

from spec import Spec, camera_keys  # noqa: E402

ARCHIVE_SUFFIXES = (".tar.gz", ".tgz", ".zip", ".tar")
COMPLETE_MARKER = ".complete"
_ID = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_JUNK = ("__MACOSX", ".DS_Store")


class DatasetError(Exception):
    """The dataset cannot be used. ``problems`` lists every reason found."""

    def __init__(self, problems: list[str] | str):
        self.problems = [problems] if isinstance(problems, str) else list(problems)
        super().__init__("\n".join(self.problems))


@dataclasses.dataclass(frozen=True)
class Prepared:
    """A dataset that is on disk and passed :func:`validate`."""

    repo_id: str  # LeRobot repo id: the folder of the dataset below ``lerobot_home``
    lerobot_home: str  # value for HF_LEROBOT_HOME
    source: str
    archive_sha256: str | None
    episodes: int
    frames: int
    fps: int
    tasks: int
    robot_type: str

    @property
    def root(self) -> Path:
        return Path(self.lerobot_home) / self.repo_id

    @property
    def name(self) -> str:
        return self.repo_id.rsplit("/", 1)[-1]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dataclasses.asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Prepared:
        if not path.is_file():
            raise DatasetError(f"no dataset is prepared yet ({path} is missing): run `ud_train.py prepare <source>`")
        return cls(**json.loads(path.read_text(encoding="utf-8")))


def home_dir() -> Path:
    """Where datasets, norm stats and checkpoints live: ``$UNIDROID_HOME`` or ``~/.cache/unidroid``."""
    return Path(os.environ.get("UNIDROID_HOME") or Path.home() / ".cache" / "unidroid").expanduser()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --- getting the files --------------------------------------------------------------------------------


def prepare(source: str, spec: Spec, *, home: Path | None = None, sha256: str | None = None,
            udcli: str = "udcli") -> Prepared:
    """Fetch ``source`` if needed, unpack it, and validate it against ``spec``.

    Args:
        source: Unidroid dataset id, path to an archive or folder, or ``hf:org/name``.
        spec: Robot interface the dataset must match.
        home: Base folder for downloads (default :func:`home_dir`).
        sha256: Expected sha256 of a local archive.
        udcli: The Unidroid CLI executable, used for a dataset id.
    """
    home = (home or home_dir()).expanduser()
    datasets = home / "datasets"
    archive_sha: str | None = None
    lerobot_home = datasets

    if source.startswith("hf:"):
        repo = source[3:]
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
            raise DatasetError(f"{source}: expected hf:<org>/<name>")
        root = _from_hugging_face(repo, datasets / repo)
    elif Path(source).expanduser().exists():
        path = Path(source).expanduser().resolve()
        if path.is_dir():
            root = find_dataset_root(path)
            lerobot_home = root.parent
        else:
            archive_sha = sha256_file(path)
            if sha256 and archive_sha != sha256.lower():
                raise DatasetError(f"sha256 mismatch for {path.name}: expected {sha256}, got {archive_sha}")
            root = find_dataset_root(_unpack_once(path, datasets / _archive_stem(path)))
    elif source.lower().endswith(ARCHIVE_SUFFIXES) or "/" in source or "\\" in source:
        raise DatasetError(f"{source}: no such file or folder")
    elif _ID.match(source):
        root = datasets / source
        if not (root / "meta" / "info.json").is_file():
            _download_with_udcli(source, datasets, udcli)
        root = find_dataset_root(root)
        archive_sha = _archive_sha(datasets, source)
    else:
        raise DatasetError(
            f"{source}: not a file, a folder, hf:<org>/<name>, or a dataset id (lowercase letters, digits, - . _)"
        )

    summary = validate(root, spec)
    repo_id = root.relative_to(lerobot_home).as_posix() if lerobot_home in (root, *root.parents) else root.name
    return Prepared(
        repo_id=repo_id,
        lerobot_home=str(lerobot_home),
        source=source,
        archive_sha256=archive_sha,
        episodes=summary["episodes"],
        frames=summary["frames"],
        fps=summary["fps"],
        tasks=summary["tasks"],
        robot_type=summary["robot_type"],
    )


def _archive_stem(path: Path) -> str:
    name = path.name
    for suffix in ARCHIVE_SUFFIXES:
        if name.lower().endswith(suffix):
            return name[: -len(suffix)]
    raise DatasetError(f"{name}: expected a folder or a .zip, .tar or .tar.gz archive")


def _unpack_once(archive: Path, target: Path) -> Path:
    if (target / COMPLETE_MARKER).is_file():
        print(f"already unpacked: {target}", file=sys.stderr)
        return target
    return safe_extract(archive, target)


def _from_hugging_face(repo: str, target: Path) -> Path:
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise DatasetError("hf: sources need huggingface_hub (pip install huggingface_hub)") from None
    snapshot_download(repo_id=repo, repo_type="dataset", local_dir=str(target))
    return find_dataset_root(target)


def _download_with_udcli(dataset_id: str, datasets: Path, udcli: str) -> None:
    datasets.mkdir(parents=True, exist_ok=True)
    command = [udcli, "dataset", "download", dataset_id, "--out", str(datasets), "--extract"]
    try:
        subprocess.run(command, check=True)
    except FileNotFoundError:
        raise DatasetError(
            f"{udcli} is not installed, so {dataset_id!r} cannot be downloaded. Install it (pip install unidroid-cli) "
            f"and run `udcli auth login` and `udcli dataset buy {dataset_id}`, or pass the downloaded archive: "
            "`ud_train.py prepare path/to/file.zip`."
        ) from None
    except subprocess.CalledProcessError as exc:
        raise DatasetError(f"`{' '.join(command)}` failed with exit code {exc.returncode}") from None


def _archive_sha(datasets: Path, dataset_id: str) -> str | None:
    for suffix in ARCHIVE_SUFFIXES:
        candidate = datasets / f"{dataset_id}{suffix}"
        if candidate.is_file():
            return sha256_file(candidate)
    return None


def find_dataset_root(folder: Path) -> Path:
    """The folder that holds ``meta/info.json``: ``folder`` itself or its only subfolder."""
    if (folder / "meta" / "info.json").is_file():
        return folder
    children = [child for child in folder.iterdir() if child.is_dir() and child.name not in _JUNK]
    if len(children) == 1 and (children[0] / "meta" / "info.json").is_file():
        return children[0]
    raise DatasetError(f"{folder}: no meta/info.json found, so this is not a LeRobot dataset folder")


# --- archives -----------------------------------------------------------------------------------------


def _name_problem(name: str) -> str | None:
    parts = name.replace("\\", "/").split("/")
    if "\\" in name or name.startswith("/") or re.match(r"^[A-Za-z]:", name) or "\x00" in name:
        return "absolute or backslash path"
    if ".." in parts:
        return "path leaves the target folder"
    return None


def safe_extract(archive: Path, target: Path) -> Path:
    """Unpack ``archive`` into ``target``, refusing anything that would land outside it.

    Files go to ``<target>.partial`` first and the folder is renamed when everything is written, so an
    interrupted unpack never looks complete. Links and device files are refused.
    """
    target = target.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir()
    root = partial.resolve()
    name = archive.name.lower()
    try:
        if name.endswith(".zip"):
            _extract_zip(archive, root)
        elif name.endswith((".tar", ".tar.gz", ".tgz")):
            _extract_tar(archive, root)
        else:
            raise DatasetError(f"{archive.name}: expected a .zip, .tar or .tar.gz archive")
        (root / COMPLETE_MARKER).write_text("ok\n", encoding="utf-8")
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    shutil.rmtree(target, ignore_errors=True)
    partial.replace(target)
    return target


def _check_space(root: Path, needed: int) -> None:
    free = shutil.disk_usage(root).free
    if needed * 1.05 > free:
        raise DatasetError(f"not enough disk space in {root}: need {needed / 2**30:.1f} GiB, {free / 2**30:.1f} free")


def _destination(root: Path, name: str) -> Path | None:
    if any(part in _JUNK for part in name.split("/")):
        return None
    problem = _name_problem(name)
    if problem:
        raise DatasetError(f"unsafe archive entry {name!r}: {problem}")
    dest = (root / name).resolve()
    if root != dest and root not in dest.parents:
        raise DatasetError(f"unsafe archive entry {name!r}: path leaves the target folder")
    return dest


def _extract_zip(archive: Path, root: Path) -> None:
    with zipfile.ZipFile(archive) as zf:
        entries = zf.infolist()
        _check_space(root, sum(e.file_size for e in entries))
        for done, entry in enumerate(entries, 1):
            if (entry.external_attr >> 16) & 0o170000 == 0o120000:
                raise DatasetError(f"unsafe archive entry {entry.filename!r}: symbolic link")
            dest = _destination(root, entry.filename)
            if dest is None:
                continue
            if entry.is_dir():
                dest.mkdir(parents=True, exist_ok=True)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(entry) as src, dest.open("wb") as out:
                shutil.copyfileobj(src, out, 1 << 20)
            if done % 2000 == 0:
                print(f"unpacked {done}/{len(entries)} files", file=sys.stderr)


def _extract_tar(archive: Path, root: Path) -> None:
    with tarfile.open(archive) as tf:
        members = tf.getmembers()
        _check_space(root, sum(m.size for m in members if m.isfile()))
        for done, member in enumerate(members, 1):
            if not (member.isfile() or member.isdir()):
                raise DatasetError(f"unsafe archive entry {member.name!r}: links and devices are not allowed")
            dest = _destination(root, member.name)
            if dest is None:
                continue
            if member.isdir():
                dest.mkdir(parents=True, exist_ok=True)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(member)
            with src, dest.open("wb") as out:
                shutil.copyfileobj(src, out, 1 << 20)
            if done % 2000 == 0:
                print(f"unpacked {done}/{len(members)} files", file=sys.stderr)


# --- checking the dataset -----------------------------------------------------------------------------


def validate(root: Path, spec: Spec) -> dict:
    """Check a LeRobot v2.x folder against ``spec``. Returns a summary; raises :class:`DatasetError`.

    Every mismatch names the ``agent.yaml`` field to change when the dataset, not the code, is right.
    """
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise DatasetError(f"{root}: missing meta/info.json")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    problems: list[str] = []

    version = str(info.get("codebase_version", ""))
    if not version.startswith("v2."):
        problems.append(
            f"codebase_version is {version or 'missing'}; OpenPI reads LeRobot v2.x (v2.1 recommended). "
            "Convert the dataset to v2.1 first."
        )
    features = info.get("features", {})
    if not isinstance(info.get("fps"), int) or info["fps"] < 1:
        problems.append("meta/info.json has no integer fps")

    _check_width(features, "observation.state", spec.state_dim, "state_dim", problems)
    _check_width(features, "action", spec.action_dim, "action_dim", problems)
    available = sorted(k.removeprefix("observation.images.") for k in features if k.startswith("observation.images."))
    for key in camera_keys(spec):
        feature = features.get(key)
        if feature is None:
            problems.append(
                f"camera {key.removeprefix('observation.images.')!r} is not in the dataset (it has: "
                f"{', '.join(available) or 'none'}); change observation.cameras in agent.yaml"
            )
        elif feature.get("dtype") not in ("video", "image"):
            problems.append(f"{key} has dtype {feature.get('dtype')!r}; expected video or image")
    if not (root / "meta" / "tasks.jsonl").is_file():
        problems.append("meta/tasks.jsonl is missing: the task text is the prompt")

    episodes = int(info.get("total_episodes", 0))
    if episodes < 1:
        problems.append("total_episodes is 0")
    else:
        problems += _missing_files(root, info, features, episodes)
    if problems:
        raise DatasetError([f"{root.name}: {p}" for p in problems])

    return {
        "episodes": episodes,
        "frames": int(info.get("total_frames", 0)),
        "fps": int(info["fps"]),
        "tasks": int(info.get("total_tasks", 0)),
        "robot_type": str(info.get("robot_type", "")),
    }


def _check_width(features: dict, key: str, expected: int, field: str, problems: list[str]) -> None:
    feature = features.get(key)
    if feature is None:
        problems.append(f"feature {key!r} is missing")
        return
    shape = feature.get("shape") or []
    if list(shape) != [expected]:
        problems.append(f"{key} has shape {list(shape)} but agent.yaml {field} is {expected}; change {field}")


def _missing_files(root: Path, info: dict, features: dict, episodes: int) -> list[str]:
    """Report episodes whose parquet or video files are absent (the archive was cut short or damaged)."""
    chunk = int(info.get("chunks_size") or 1000)
    data_path, video_path = info.get("data_path"), info.get("video_path")
    if not data_path or not video_path:
        return ["meta/info.json lacks data_path or video_path"]
    video_keys = [key for key, feature in features.items() if feature.get("dtype") == "video"]
    missing: list[str] = []
    for index in range(episodes):
        paths = [data_path.format(episode_chunk=index // chunk, episode_index=index)]
        paths += [video_path.format(episode_chunk=index // chunk, video_key=key, episode_index=index)
                  for key in video_keys]
        missing += [p for p in paths if not (root / p).is_file()]
    if not missing:
        return []
    shown = ", ".join(missing[:3])
    return [f"{len(missing)} file(s) are missing, for example {shown}. Download or unpack the dataset again."]
