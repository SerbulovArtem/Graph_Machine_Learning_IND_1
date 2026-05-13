from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from loguru import logger
import typer
from torch_geometric.datasets import ICEWS18

from src.config import PROCESSED_DATA_DIR

app = typer.Typer()


def _download_file(url: str, destination: Path, overwrite: bool = False) -> None:
    """Download a file to a destination path."""
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() and not overwrite:
        logger.info(f"Skipping existing file: {destination}")
        return

    logger.info(f"Downloading {url} -> {destination}")
    try:
        with urlopen(url, timeout=30) as response:
            content = response.read()
        destination.write_bytes(content)
    except (HTTPError, URLError, TimeoutError) as exc:
        raise RuntimeError(f"Failed to download {url}: {exc}") from exc


@app.command()
def download_icews18_mappings(
    output_dir: Path = PROCESSED_DATA_DIR / "ICEWS18",
    entity_url: str = "https://raw.githubusercontent.com/INK-USC/RE-Net/master/data/ICEWS18/entity2id.txt",
    relation_url: str = "https://raw.githubusercontent.com/INK-USC/RE-Net/master/data/ICEWS18/relation2id.txt",
    overwrite: bool = False,
) -> None:
    """Download ICEWS18 entity/relation mapping files from RE-Net."""
    entity_path = output_dir / "entity2id.txt"
    relation_path = output_dir / "relation2id.txt"

    _download_file(entity_url, entity_path, overwrite=overwrite)
    _download_file(relation_url, relation_path, overwrite=overwrite)

    logger.success(f"Mapping files are ready in {output_dir}")


@app.command()
def download_icews18_dataset(
    data_root: Path = PROCESSED_DATA_DIR / "ICEWS18",
    download_splits: list[str] = ["train", "val", "test"],
) -> None:
    """Download and preprocess the ICEWS18 dataset with PyTorch Geometric."""
    logger.info(f"Preparing ICEWS18 dataset in {data_root}")

    for split in download_splits:
        logger.info(f"Loading split: {split}")
        ICEWS18(root=str(data_root), split=split)

    logger.success(f"ICEWS18 dataset is ready in {data_root}")


@app.command()
def main(
    output_dir: Path = PROCESSED_DATA_DIR / "ICEWS18",
    overwrite: bool = False,
) -> None:
    """Default command: download ICEWS18 mappings and dataset."""
    download_icews18_mappings(output_dir=output_dir)
    download_icews18_dataset(data_root=output_dir)


if __name__ == "__main__":
    app()
