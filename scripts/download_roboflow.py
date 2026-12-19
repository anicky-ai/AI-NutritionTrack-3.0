"""Download Indonesian food dataset from Roboflow using credentials in .env.

Usage:
    python scripts/download_roboflow.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "datasets" / "deteksi-makanan-indonesia"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def load_env_file(env_path: Path) -> None:
    """Load key=value pairs from .env without overriding existing environment vars."""
    if not env_path.is_file():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path, override=False)
        return
    except ImportError:
        pass

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)


def get_required_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise SystemExit(
            f"Error: Environment variable '{name}' tidak ditemukan atau kosong di .env."
        )
    return value


def _count_images(directory: Path) -> int:
    if not directory.is_dir():
        return 0
    return sum(
        1
        for p in directory.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def _resolve_split_relpath(dataset_dir: Path, raw_value: Optional[str], fallbacks: List[str]) -> Optional[str]:
    """Find a valid relative split path inside dataset_dir (e.g. 'train/images')."""
    candidates: List[str] = []
    if raw_value:
        cleaned = str(raw_value).replace("\\", "/").strip()
        while cleaned.startswith("../"):
            cleaned = cleaned[3:]
        while cleaned.startswith("./"):
            cleaned = cleaned[2:]
        candidates.append(cleaned)
    candidates.extend(fallbacks)

    for rel in candidates:
        candidate = dataset_dir / rel
        if candidate.is_dir():
            return rel
    return None


def _normalize_names(raw_names: object) -> List[str]:
    if isinstance(raw_names, list):
        return [str(n) for n in raw_names]
    if isinstance(raw_names, dict):
        items: List[Tuple[int, str]] = sorted(
            ((int(k), str(v)) for k, v in raw_names.items()),
            key=lambda kv: kv[0],
        )
        return [v for _, v in items]
    return []


def fix_and_verify_data_yaml(data_yaml_path: Path) -> Dict[str, object]:
    """Normalize train/val/test paths in data.yaml so they work with Ultralytics YOLO26."""
    import yaml

    dataset_dir = data_yaml_path.parent.resolve()
    raw_content = yaml.safe_load(data_yaml_path.read_text(encoding="utf-8")) or {}

    updated: Dict[str, object] = dict(raw_content)

    # Ultralytics resolves relative split entries from `path` (or data.yaml parent).
    # Keeping `train/images`, `valid/images`, `test/images` portable makes the folder
    # work both locally and when uploaded to Google Colab.
    split_specs = {
        "train": ["train/images", "train"],
        "val": ["valid/images", "val/images", "valid", "val"],
        "test": ["test/images", "test"],
    }

    split_report: Dict[str, Tuple[Optional[str], int]] = {}
    for key, fallbacks in split_specs.items():
        raw_val = raw_content.get(key)
        resolved_rel = _resolve_split_relpath(
            dataset_dir, str(raw_val) if raw_val else None, fallbacks
        )
        if resolved_rel is not None:
            updated[key] = resolved_rel
            split_report[key] = (resolved_rel, _count_images(dataset_dir / resolved_rel))
        elif key in updated:
            split_report[key] = (str(updated[key]), 0)
        else:
            split_report[key] = (None, 0)

    # Set `path` to dataset root directory? Leave portable relative path only when
    # writing local YAML, or use dataset_dir explicitly if Ultralytics needs it.
    # Actually Ultralytics >=8.x treats `path: .` carefully depending on CWD, so
    # storing the resolved local absolute path in `path` ensures reliability when
    # invoking YOLO from any working directory (and Colab notebook rewrites `path`).
    updated["path"] = str(dataset_dir).replace("\\", "/")

    names = _normalize_names(updated.get("names"))
    updated["names"] = names
    updated["nc"] = len(names) if names else int(updated.get("nc", 0))

    # Preserve Roboflow metadata cleanly if present
    data_yaml_path.write_text(
        yaml.safe_dump(updated, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    print("\n=== Verifikasi Split Dataset ===")
    for key in ("train", "val", "test"):
        rel, count = split_report[key]
        if rel is None:
            print(f"  {key:5s}: (tidak ada)")
        else:
            print(f"  {key:5s}: {rel} ({count} gambar)")

    return updated


def print_data_yaml_summary(data_yaml_path: Path, data: Dict[str, object]) -> None:
    names = _normalize_names(data.get("names"))
    nc = data.get("nc", len(names))
    print(f"\n=== Isi data.yaml ({data_yaml_path}) ===")
    print(f"path: {data.get('path')}")
    print(f"train: {data.get('train')}")
    print(f"val: {data.get('val')}")
    if "test" in data:
        print(f"test: {data.get('test')}")
    print(f"nc: {nc}")
    print("names:")
    for idx, name in enumerate(names):
        print(f"  {idx}: {name}")


def main() -> int:
    load_env_file(DEFAULT_ENV_PATH)

    api_key = get_required_env("ROBOFLOW_API_KEY")
    workspace_id = get_required_env("ROBOFLOW_WORKSPACE")
    project_id = get_required_env("ROBOFLOW_PROJECT_ID")
    version_raw = get_required_env("ROBOFLOW_VERSION")

    try:
        version_num = int(version_raw)
    except ValueError:
        raise SystemExit(
            f"Error: ROBOFLOW_VERSION harus berupa angka bulat, bukan '{version_raw}'."
        )

    from roboflow import Roboflow

    DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Mengunduh dataset Roboflow: {workspace_id}/{project_id} (v{version_num})")
    print(f"Format: yolov8 | Tujuan: {DEFAULT_OUTPUT_DIR}")

    try:
        rf = Roboflow(api_key=api_key)
        project = rf.workspace(workspace_id).project(project_id)
        version = project.version(version_num)
        dataset = version.download(
            "yolov8",
            location=str(DEFAULT_OUTPUT_DIR),
            overwrite=True,
        )
    except Exception as exc:
        safe_msg = str(exc).replace(api_key, "***")
        raise SystemExit(f"Error saat mengunduh dataset dari Roboflow: {safe_msg}") from None

    dataset_location = Path(dataset.location).resolve()
    data_yaml_path = dataset_location / "data.yaml"
    if not data_yaml_path.is_file():
        candidates = list(dataset_location.rglob("data.yaml"))
        if not candidates:
            raise SystemExit(f"Error: data.yaml tidak ditemukan di {dataset_location}")
        data_yaml_path = candidates[0]

    data = fix_and_verify_data_yaml(data_yaml_path)
    print_data_yaml_summary(data_yaml_path, data)
    return 0


if __name__ == "__main__":
    sys.exit(main())
