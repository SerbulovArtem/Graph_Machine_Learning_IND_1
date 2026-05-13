from pathlib import Path
import shutil
import sys
import subprocess
import zipfile
from urllib.request import urlopen
import os
from loguru import logger

from src.config import PROCESSED_DATA_DIR


def download_and_extract(url: str, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    zip_path = dest / "renet_master.zip"
    logger.info(f"Downloading {url} -> {zip_path}")
    with urlopen(url) as resp:
        zip_path.write_bytes(resp.read())
    logger.info("Extracting zip archive...")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(dest)
    # Find extracted dir (look for RE-Net-master or similar)
    for child in dest.iterdir():
        if child.is_dir() and (child.name.startswith("RE-Net") or child.name.lower() == "renet"):
            logger.info(f"Found extracted directory: {child}")
            return child
    # Fallback: list and pick first non-zip dir
    dirs = [d for d in dest.iterdir() if d.is_dir() and d.name != "__pycache__"]
    if dirs:
        logger.warning(f"Could not match pattern, using first dir: {dirs[0]}")
        return dirs[0]
    raise RuntimeError(f"Could not find extracted RE-Net directory in {dest}. Contents: {list(dest.iterdir())}")


def prepare_dataset(icews18_raw: Path, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    # Copy expected files: train.txt, valid.txt, test.txt, stat.txt if present
    for fname in ("train.txt", "valid.txt", "test.txt", "stat.txt"):
        src = icews18_raw / fname
        if src.exists():
            shutil.copy(src, target_dir / fname)
            logger.info(f"Copied {src} -> {target_dir / fname}")
        else:
            logger.warning(f"Source file not found: {src}")


def ensure_stat_file(dataset_dir: Path) -> None:
    stat_path = dataset_dir / "stat.txt"
    if stat_path.exists():
        return
    files = [dataset_dir / "train.txt", dataset_dir / "valid.txt", dataset_dir / "test.txt"]
    max_ent = -1
    max_rel = -1
    for fpath in files:
        if not fpath.exists():
            continue
        with open(fpath, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 3:
                    continue
                s, r, o = int(parts[0]), int(parts[1]), int(parts[2])
                max_ent = max(max_ent, s, o)
                max_rel = max(max_rel, r)
    if max_ent >= 0 and max_rel >= 0:
        stat_path.write_text(f"{max_ent + 1} {max_rel + 1}\n", encoding="utf-8")
        logger.info(f"Generated missing stat.txt at {stat_path}")


def resolve_local_dataset(dataset: str) -> Path | None:
    candidates = [
        Path("data") / dataset,
        Path("data") / "processed" / dataset,
        Path("data") / "processed" / dataset / "raw",
        PROCESSED_DATA_DIR / dataset,
        PROCESSED_DATA_DIR / dataset / "raw",
    ]
    for cand in candidates:
        if (cand / "train.txt").exists() and (cand / "valid.txt").exists() and (cand / "test.txt").exists():
            return cand
    return None


def run_renet(dataset: str = "ICEWS18", gpu: int = -1, pretrain: bool = True, train: bool = True):
    base = Path("third_party")
    repo_url = "https://github.com/INK-USC/RE-Net/archive/refs/heads/master.zip"
    extracted = download_and_extract(repo_url, base)

    # Prepare dataset inside extracted RE-Net repo (faithful expected layout).
    extracted_data_dir = extracted / "data" / dataset
    extracted_data_dir.mkdir(parents=True, exist_ok=True)

    local_dataset = resolve_local_dataset(dataset)
    if local_dataset is None:
        raise RuntimeError(
            f"Could not find local dataset files for {dataset}. Expected train/valid/test.txt in data paths."
        )

    logger.info(f"Using local dataset source: {local_dataset}")
    for fname in ("train.txt", "valid.txt", "test.txt", "stat.txt"):
        src = local_dataset / fname
        dst = extracted_data_dir / fname
        if src.exists():
            shutil.copy(src, dst)

    ensure_stat_file(extracted_data_dir)

    # RE-Net requires history graph preprocessing.
    preprocess_script = extracted_data_dir / "get_history_graph.py"
    if preprocess_script.exists():
        logger.info("Running get_history_graph.py preprocessing")
        subprocess.run([sys.executable, "get_history_graph.py"], cwd=extracted_data_dir, check=True)
    else:
        logger.warning(
            f"Missing get_history_graph.py in {extracted_data_dir}. "
            "Pretrain/train may fail without generated history files."
        )

    python = sys.executable
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path.cwd()) + os.pathsep + env.get("PYTHONPATH", "")

    if pretrain:
        logger.info("Running pretrain.py from RE-Net repo")
        cmd = [python, "pretrain.py", "-d", dataset, "--gpu", str(gpu), "--n-hidden", "200"]
        subprocess.run(cmd, cwd=extracted, check=True, env=env)

    if train:
        logger.info("Running train.py from RE-Net repo")
        cmd = [python, "train.py", "-d", dataset, "--gpu", str(gpu), "--n-hidden", "200"]
        subprocess.run(cmd, cwd=extracted, check=True, env=env)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="ICEWS18")
    parser.add_argument("--gpu", type=int, default=-1)
    parser.add_argument("--no-pretrain", action="store_true")
    parser.add_argument("--no-train", action="store_true")
    args = parser.parse_args()
    run_renet(dataset=args.dataset, gpu=args.gpu, pretrain=not args.no_pretrain, train=not args.no_train)
