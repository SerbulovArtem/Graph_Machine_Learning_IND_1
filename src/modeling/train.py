from pathlib import Path
from collections import defaultdict
import csv
import json
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.optim as optim
import typer
from loguru import logger
from tqdm.auto import tqdm

from src.config import FIGURES_DIR, MODELS_DIR
from src.modeling.renet_pyg import RENet, RENetGlobal

app = typer.Typer()


def load_quadruples(in_path: Path, file_name: str) -> tuple[np.ndarray, list[int]]:
    """Load quadruples as (subject, relation, object, time)."""
    quadruples = []
    times = set()
    with open(in_path / file_name, "r", encoding="utf-8") as file_handle:
        for line in file_handle:
            parts = line.strip().split()
            if len(parts) < 4:
                continue
            subject, relation, obj, time = map(int, parts[:4])
            quadruples.append([subject, relation, obj, time])
            times.add(time)
    quadruples_array = np.asarray(quadruples, dtype=np.int64)
    return quadruples_array, sorted(times)


def get_stat(dataset_dir: Path) -> tuple[int, int]:
    """Read entity and relation counts from stat.txt, or infer them."""
    stat_file = dataset_dir / "stat.txt"
    if stat_file.exists():
        with open(stat_file, "r", encoding="utf-8") as file_handle:
            line = file_handle.readline().strip().split()
            if len(line) >= 2:
                return int(line[0]), int(line[1])

    max_entity = -1
    max_relation = -1
    for split_name in ("train.txt", "valid.txt", "test.txt"):
        split_file = dataset_dir / split_name
        if not split_file.exists():
            continue
        with open(split_file, "r", encoding="utf-8") as file_handle:
            for line in file_handle:
                parts = line.strip().split()
                if len(parts) < 4:
                    continue
                subject, relation, obj = map(int, parts[:3])
                max_entity = max(max_entity, subject, obj)
                max_relation = max(max_relation, relation)

    if max_entity < 0 or max_relation < 0:
        raise FileNotFoundError(f"Could not infer counts from {dataset_dir}")

    return max_entity + 1, max_relation + 1


def build_streaming_histories(
    batch_data: np.ndarray,
    subject_state: dict[int, list[tuple[int, int, int]]],
    object_state: dict[int, list[tuple[int, int, int]]],
) -> tuple[list[list[tuple[int, int, int]]], list[list[tuple[int, int, int]]]]:
    """Build per-sample histories from chronological data and update state."""
    subject_histories: list[list[tuple[int, int, int]]] = []
    object_histories: list[list[tuple[int, int, int]]] = []

    for subject, relation, obj, time in batch_data:
        subject_histories.append(list(subject_state.get(int(subject), [])))
        object_histories.append(list(object_state.get(int(obj), [])))

        subject_state.setdefault(int(subject), []).append((int(relation), int(obj), int(time)))
        object_state.setdefault(int(obj), []).append((int(relation), int(subject), int(time)))

    return subject_histories, object_histories


def compute_ranking_metrics(
    ranks: np.ndarray, hits_at: list[int] = None
) -> dict[str, float]:
    """Compute MRR and Hits@K from array of ranks (1-indexed)."""
    if hits_at is None:
        hits_at = [1, 3, 10]

    ranks = np.asarray(ranks, dtype=np.float32)
    metrics = {
        "mrr": float(np.mean(1.0 / ranks)),
    }
    for k in hits_at:
        metrics[f"hits@{k}"] = float(np.mean(ranks <= k))

    return metrics


def save_training_artifacts(
    dataset: str,
    model_dir: Path,
    epoch_results: list[dict[str, float | int]],
) -> tuple[Path, Path, Path]:
    """Persist training metrics and save a loss curve plot."""
    output_dir = model_dir / dataset
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "training_results.csv"
    json_path = output_dir / "training_results.json"

    with open(csv_path, "w", newline="", encoding="utf-8") as file_handle:
        writer = csv.DictWriter(file_handle, fieldnames=["epoch", "avg_loss", "epoch_seconds"])
        writer.writeheader()
        writer.writerows(epoch_results)

    with open(json_path, "w", encoding="utf-8") as file_handle:
        json.dump(epoch_results, file_handle, indent=2)

    figure_dir = FIGURES_DIR / dataset
    figure_dir.mkdir(parents=True, exist_ok=True)
    plot_path = figure_dir / "training_loss.png"

    epochs = [int(result["epoch"]) for result in epoch_results]
    losses = [float(result["avg_loss"]) for result in epoch_results]

    plt.figure(figsize=(9, 5))
    plt.plot(epochs, losses, marker="o", linewidth=2)
    plt.title(f"Training Loss per Epoch ({dataset})")
    plt.xlabel("Epoch")
    plt.ylabel("Average Loss")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close()

    return csv_path, json_path, plot_path


@torch.no_grad()
def evaluate(
    model: RENet,
    test_data: np.ndarray,
    all_known_triples: set[tuple[int, int, int]],
    num_nodes: int,
    use_cuda: bool,
    batch_size: int = 256,
    subject_state: dict[int, list[tuple[int, int, int]]] = None,
    object_state: dict[int, list[tuple[int, int, int]]] = None,
) -> dict[str, dict[str, float]]:
    """
    Evaluate link prediction metrics (vectorized for speed).
    
    For each test triple (s, r, o):
    - Score all candidate objects given s, r
    - Filter out known triples (s, r, *)
    - Rank and compute rank, MRR, Hits@K
    
    Symmetrically score all subjects given o, r.
    """
    if subject_state is None:
        subject_state = {}
    if object_state is None:
        object_state = {}

    model.eval()
    device = next(model.parameters()).device

    subject_ranks = []
    object_ranks = []

    logger.info(f"Evaluating on {len(test_data)} test samples")

    # Process test data in batches
    for batch_start in range(0, len(test_data), batch_size):
        batch_end = min(batch_start + batch_size, len(test_data))
        batch_np = test_data[batch_start:batch_end]
        current_batch_size = batch_end - batch_start

        # Build histories for this batch
        subject_histories, object_histories = build_streaming_histories(
            batch_np, subject_state, object_state
        )
        batch_tensor = torch.from_numpy(batch_np[:, :3]).long()
        if use_cuda:
            batch_tensor = batch_tensor.cuda()

        s_batch = batch_tensor[:, 0]
        r_batch = batch_tensor[:, 1]
        o_batch = batch_tensor[:, 2]

        # --- Score all objects given (s, r) ---
        # Create batch triplets (model only uses s, r, history; ignores the third element)
        dummy_obj = torch.zeros_like(s_batch)
        cand_batch_obj = torch.stack([s_batch, r_batch, dummy_obj], dim=1)

        # Score in one vectorized pass: (batch_size, num_nodes)
        scores_obj_all = model._predict_scores(
            cand_batch_obj, subject_histories, object_histories, subject=False
        )
        scores_obj_all = scores_obj_all.cpu().numpy()

        for idx in range(current_batch_size):
            s, r, o = int(s_batch[idx].item()), int(r_batch[idx].item()), int(o_batch[idx].item())
            scores_obj = scores_obj_all[idx].copy()

            # Filter: remove known triples (s, r, *)
            for cand_obj in range(num_nodes):
                if (s, r, cand_obj) in all_known_triples:
                    scores_obj[cand_obj] = -np.inf

            # Rank true object
            true_score = scores_obj[o]
            rank_obj = int(np.sum(scores_obj > true_score)) + 1
            object_ranks.append(rank_obj)

        # --- Score all subjects given (o, r, *) ---
        dummy_sub = torch.zeros_like(o_batch)
        cand_batch_sub = torch.stack([dummy_sub, r_batch, o_batch], dim=1)

        # Score in one vectorized pass: (batch_size, num_nodes)
        scores_sub_all = model._predict_scores(
            cand_batch_sub, subject_histories, object_histories, subject=True
        )
        scores_sub_all = scores_sub_all.cpu().numpy()

        for idx in range(current_batch_size):
            s, r, o = int(s_batch[idx].item()), int(r_batch[idx].item()), int(o_batch[idx].item())
            scores_sub = scores_sub_all[idx].copy()

            # Filter: remove known triples (*, r, o)
            for cand_sub in range(num_nodes):
                if (cand_sub, r, o) in all_known_triples:
                    scores_sub[cand_sub] = -np.inf

            # Rank true subject
            true_score = scores_sub[s]
            rank_sub = int(np.sum(scores_sub > true_score)) + 1
            subject_ranks.append(rank_sub)

    subject_metrics = compute_ranking_metrics(np.array(subject_ranks))
    object_metrics = compute_ranking_metrics(np.array(object_ranks))

    return {
        "subject": subject_metrics,
        "object": object_metrics,
    }


@app.command()
def main(
    dataset: str = typer.Option("ICEWS18", help="Dataset name"),
    data_dir: Path = typer.Option(Path("data/processed"), help="Dataset root containing ICEWS18/raw"),
    model_dir: Path = typer.Option(MODELS_DIR, help="Directory for saved checkpoints"),
    n_hidden: int = typer.Option(200, help="Hidden dimension"),
    dropout: float = typer.Option(0.5, help="Dropout rate"),
    lr: float = typer.Option(1e-3, help="Learning rate"),
    max_epochs: int = typer.Option(20, help="Max epochs"),
    batch_size: int = typer.Option(1024, help="Batch size"),
    gpu: int = typer.Option(0, help="GPU device (-1 for CPU)"),
    grad_norm: float = typer.Option(1.0, help="Gradient clipping norm"),
    seq_len: int = typer.Option(10, help="History sequence length"),
    num_k: int = typer.Option(10, help="Top-k cutoff"),
    max_train_samples: int = typer.Option(0, help="Optional cap for smoke tests; 0 uses all training samples"),
) -> None:
    """Train a PyG-based RE-Net port on ICEWS18."""
    use_cuda = gpu >= 0 and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(gpu)
    else:
        logger.info("Using CPU")

    seed = 999
    np.random.seed(seed)
    torch.manual_seed(seed)

    dataset_dir = data_dir / dataset / "raw"
    if not (dataset_dir / "train.txt").exists():
        dataset_dir = data_dir / dataset
    if not (dataset_dir / "train.txt").exists():
        raise FileNotFoundError(f"Could not find ICEWS18 split files under {data_dir}")

    num_nodes, num_rels = get_stat(dataset_dir)
    logger.info(f"Dataset: {dataset} | Nodes: {num_nodes} | Rels: {num_rels}")

    train_data, _ = load_quadruples(dataset_dir, "train.txt")
    valid_data, _ = load_quadruples(dataset_dir, "valid.txt")
    test_data, _ = load_quadruples(dataset_dir, "test.txt")

    if max_train_samples > 0:
        train_data = train_data[:max_train_samples]
        logger.info(f"Using capped training subset: {len(train_data)} samples")

    logger.info(
        f"Train: {len(train_data)} | Valid: {len(valid_data)} | Test: {len(test_data)}"
    )

    model = RENet(
        num_nodes=num_nodes,
        h_dim=n_hidden,
        num_rels=num_rels,
        dropout=dropout,
        seq_len=seq_len,
        num_k=num_k,
    )
    global_model = RENetGlobal(
        num_nodes=num_nodes,
        h_dim=n_hidden,
        num_rels=num_rels,
        dropout=dropout,
        seq_len=seq_len,
    )

    if use_cuda:
        model.cuda()
        global_model.cuda()

    model.graph_dict = {}
    model.global_emb = {}

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / dataset).mkdir(parents=True, exist_ok=True)
    epoch_results: list[dict[str, float]] = []

    logger.info("Starting chronological RE-Net training")
    epoch_bar = tqdm(range(1, max_epochs + 1), desc="Epochs", unit="epoch")
    for epoch in epoch_bar:
        epoch_start = perf_counter()
        model.train()
        subject_state: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
        object_state: dict[int, list[tuple[int, int, int]]] = defaultdict(list)

        loss_epoch = 0.0
        batch_count = 0

        batch_bar = tqdm(
            range(0, len(train_data), batch_size),
            desc=f"Epoch {epoch:04d}",
            unit="batch",
            leave=False,
        )

        for batch_start in batch_bar:
            batch_end = min(batch_start + batch_size, len(train_data))
            batch_np = train_data[batch_start:batch_end]
            subject_histories, object_histories = build_streaming_histories(
                batch_np, subject_state, object_state
            )

            batch_tensor = torch.from_numpy(batch_np[:, :3]).long()
            if use_cuda:
                batch_tensor = batch_tensor.cuda()

            loss_subject = model(batch_tensor, subject_histories, object_histories, model.graph_dict, subject=True)
            loss_object = model(batch_tensor, subject_histories, object_histories, model.graph_dict, subject=False)
            loss = loss_subject + loss_object

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_norm)
            optimizer.step()

            loss_epoch += float(loss.item())
            batch_count += 1
            batch_bar.set_postfix(loss=f"{float(loss.item()):.4f}")

        avg_loss = loss_epoch / max(batch_count, 1)
        epoch_seconds = perf_counter() - epoch_start
        epoch_results.append(
            {
                "epoch": epoch,
                "avg_loss": float(avg_loss),
                "epoch_seconds": float(epoch_seconds),
            }
        )
        logger.info(f"Epoch {epoch:04d} | Loss {avg_loss:.4f} | Time {epoch_seconds:.2f}s")
        epoch_bar.set_postfix(loss=f"{avg_loss:.4f}", seconds=f"{epoch_seconds:.1f}")

        if epoch % 5 == 0:
            checkpoint_path = model_dir / dataset / f"renet_epoch{epoch}.pth"
            torch.save({"state_dict": model.state_dict(), "epoch": epoch}, checkpoint_path)
            logger.info(f"Saved checkpoint: {checkpoint_path}")

    epoch_bar.close()

    final_path = model_dir / dataset / "renet_final.pth"
    torch.save({"state_dict": model.state_dict()}, final_path)
    csv_path, json_path, plot_path = save_training_artifacts(dataset, model_dir, epoch_results)
    logger.success(f"Training complete. Saved final model to {final_path}")
    logger.success(f"Saved training results CSV to {csv_path}")
    logger.success(f"Saved training results JSON to {json_path}")
    logger.success(f"Saved training loss plot to {plot_path}")


@app.command()
def eval_model(
    dataset: str = typer.Option("ICEWS18", help="Dataset name"),
    data_dir: Path = typer.Option(Path("data/processed"), help="Dataset root containing ICEWS18/raw"),
    model_dir: Path = typer.Option(MODELS_DIR, help="Directory with saved checkpoints"),
    checkpoint: str = typer.Option("renet_final.pth", help="Checkpoint filename to load"),
    n_hidden: int = typer.Option(200, help="Hidden dimension"),
    dropout: float = typer.Option(0.5, help="Dropout rate"),
    gpu: int = typer.Option(0, help="GPU device (-1 for CPU)"),
    seq_len: int = typer.Option(10, help="History sequence length"),
    num_k: int = typer.Option(10, help="Top-k cutoff"),
    batch_size: int = typer.Option(256, help="Evaluation batch size"),
) -> None:
    """Evaluate trained RE-Net on validation and test splits."""
    use_cuda = gpu >= 0 and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(gpu)
    else:
        logger.info("Using CPU")

    seed = 999
    np.random.seed(seed)
    torch.manual_seed(seed)

    dataset_dir = data_dir / dataset / "raw"
    if not (dataset_dir / "train.txt").exists():
        dataset_dir = data_dir / dataset
    if not (dataset_dir / "train.txt").exists():
        raise FileNotFoundError(f"Could not find ICEWS18 split files under {data_dir}")

    num_nodes, num_rels = get_stat(dataset_dir)
    logger.info(f"Dataset: {dataset} | Nodes: {num_nodes} | Rels: {num_rels}")

    train_data, _ = load_quadruples(dataset_dir, "train.txt")
    valid_data, _ = load_quadruples(dataset_dir, "valid.txt")
    test_data, _ = load_quadruples(dataset_dir, "test.txt")

    logger.info(f"Train: {len(train_data)} | Valid: {len(valid_data)} | Test: {len(test_data)}")

    # Build set of known triples from training set
    known_triples = set()
    for s, r, o, _ in train_data:
        known_triples.add((int(s), int(r), int(o)))

    # Load model
    model = RENet(
        num_nodes=num_nodes,
        h_dim=n_hidden,
        num_rels=num_rels,
        dropout=dropout,
        seq_len=seq_len,
        num_k=num_k,
    )

    checkpoint_path = model_dir / dataset / checkpoint
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    logger.info(f"Loading checkpoint: {checkpoint_path}")
    state_dict = torch.load(checkpoint_path, weights_only=False)
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        model.load_state_dict(state_dict["state_dict"])
    else:
        model.load_state_dict(state_dict)

    if use_cuda:
        model.cuda()

    # Evaluate on validation and test
    logger.info("\n=== Validation Set Evaluation ===")
    subject_state = defaultdict(list)
    object_state = defaultdict(list)
    val_metrics = evaluate(
        model,
        valid_data,
        known_triples,
        num_nodes,
        use_cuda,
        batch_size=batch_size,
        subject_state=subject_state,
        object_state=object_state,
    )

    logger.info(
        f"Subject Prediction - MRR: {val_metrics['subject']['mrr']:.4f}, "
        f"Hits@1: {val_metrics['subject']['hits@1']:.4f}, "
        f"Hits@3: {val_metrics['subject']['hits@3']:.4f}, "
        f"Hits@10: {val_metrics['subject']['hits@10']:.4f}"
    )
    logger.info(
        f"Object Prediction - MRR: {val_metrics['object']['mrr']:.4f}, "
        f"Hits@1: {val_metrics['object']['hits@1']:.4f}, "
        f"Hits@3: {val_metrics['object']['hits@3']:.4f}, "
        f"Hits@10: {val_metrics['object']['hits@10']:.4f}"
    )

    logger.info("\n=== Test Set Evaluation ===")
    subject_state = defaultdict(list)
    object_state = defaultdict(list)
    test_metrics = evaluate(
        model,
        test_data,
        known_triples,
        num_nodes,
        use_cuda,
        batch_size=batch_size,
        subject_state=subject_state,
        object_state=object_state,
    )

    logger.info(
        f"Subject Prediction - MRR: {test_metrics['subject']['mrr']:.4f}, "
        f"Hits@1: {test_metrics['subject']['hits@1']:.4f}, "
        f"Hits@3: {test_metrics['subject']['hits@3']:.4f}, "
        f"Hits@10: {test_metrics['subject']['hits@10']:.4f}"
    )
    logger.info(
        f"Object Prediction - MRR: {test_metrics['object']['mrr']:.4f}, "
        f"Hits@1: {test_metrics['object']['hits@1']:.4f}, "
        f"Hits@3: {test_metrics['object']['hits@3']:.4f}, "
        f"Hits@10: {test_metrics['object']['hits@10']:.4f}"
    )

    logger.success("Evaluation complete")


if __name__ == "__main__":
    app()
