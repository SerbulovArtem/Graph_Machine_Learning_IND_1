"""Commands for preparing the UPFD dataset in the `fake_news` package."""
from __future__ import annotations

import os
from pathlib import Path

from loguru import logger
import typer
from torch_geometric.data import download_google_url, extract_zip
from torch_geometric.datasets import UPFD

from .config import PROCESSED_DATA_DIR

app = typer.Typer()

SUPPORTED_UPFD_NAMES = ("politifact", "gossipcop")
SUPPORTED_UPFD_FEATURES = ("profile", "spacy", "bert", "content")
SUPPORTED_UPFD_SPLITS = ("train", "val", "test")
UPFD_FILE_IDS = {
    "politifact": "1toou2GO0agoY_OS54LaCWEECQfe93nuq",
    "gossipcop": "1DkMAzC7XUUciAxsSujRJt3sq1MqaVI3g",
}
EXPECTED_RAW_FILES = (
    "node_graph_id.npy",
    "graph_labels.npy",
    "A.txt",
    "train_idx.npy",
    "val_idx.npy",
    "test_idx.npy",
    "new_profile_feature.npz",
    "new_spacy_feature.npz",
    "new_bert_feature.npz",
    "new_content_feature.npz",
)


def _ensure_supported_values(name: str, feature: str, splits: list[str]) -> None:
    if name not in SUPPORTED_UPFD_NAMES:
        raise typer.BadParameter(
            f"Unsupported UPFD name: {name}. Expected one of {SUPPORTED_UPFD_NAMES}"
        )
    if feature not in SUPPORTED_UPFD_FEATURES:
        raise typer.BadParameter(
            f"Unsupported UPFD feature: {feature}. Expected one of {SUPPORTED_UPFD_FEATURES}"
        )

    invalid_splits = [split for split in splits if split not in SUPPORTED_UPFD_SPLITS]
    if invalid_splits:
        raise typer.BadParameter(
            f"Unsupported UPFD split(s): {invalid_splits}. Expected values from {SUPPORTED_UPFD_SPLITS}"
        )


def _raw_dir(root: Path, name: str) -> Path:
    return root / name / "raw"


def _processed_dir(root: Path, name: str, feature: str) -> Path:
    return root / name / "processed" / feature


def _raw_files_present(raw_dir: Path) -> bool:
    return all((raw_dir / filename).exists() for filename in EXPECTED_RAW_FILES)


def _download_upfd_raw_from_google_drive(root: Path, name: str) -> Path:
    raw_dir = _raw_dir(root, name)
    if _raw_files_present(raw_dir):
        logger.info(f"UPFD raw files already present in {raw_dir}")
        return raw_dir

    raw_dir.mkdir(parents=True, exist_ok=True)
    file_id = UPFD_FILE_IDS[name]
    archive_path = download_google_url(file_id, raw_dir, "data.zip")
    extract_zip(archive_path, raw_dir)
    os.remove(archive_path)
    return raw_dir



def _load_upfd_split(
    root: Path,
    name: str,
    feature: str,
    split: str,
    force_reload: bool = False,
) -> int:
    """Instantiate a UPFD split so PyG processes it and loads the processed split."""
    dataset = UPFD(
        root=str(root),
        name=name,
        feature=feature,
        split=split,
        force_reload=force_reload,
    )
    return len(dataset)


@app.command()
def download_upfd_dataset(
    root: Path = PROCESSED_DATA_DIR / "UPFD",
    name: str = "gossipcop", #politifact, gossipcop
    feature: str = "bert",
    splits: list[str] = ["train", "val", "test"],
    force_reload: bool = False,
) -> None:
    """Download and preprocess UPFD splits via torch_geometric.datasets.UPFD."""
    _ensure_supported_values(name=name, feature=feature, splits=splits)

    logger.info(f"Preparing UPFD dataset at {root} | name={name} | feature={feature}")
    root.mkdir(parents=True, exist_ok=True)

    raw_dir = _download_upfd_raw_from_google_drive(root=root, name=name)
    logger.info(f"Prepared UPFD raw files in {raw_dir}")

    for split in splits:
        logger.info(f"Loading UPFD split: {split}")
        count = _load_upfd_split(
            root=root,
            name=name,
            feature=feature,
            split=split,
            force_reload=force_reload,
        )
        logger.success(f"Loaded {count} graphs for split={split}")

    logger.success(f"UPFD dataset is ready in {root}")


@app.command()
def main(
    root: Path = PROCESSED_DATA_DIR / "UPFD",
    name: str = "gossipcop",
    feature: str = "bert",
    force_reload: bool = False,
) -> None:
    """Default command: prepare all UPFD splits."""
    download_upfd_dataset(root=root, name=name, feature=feature, force_reload=force_reload)


if __name__ == "__main__":
    app()
