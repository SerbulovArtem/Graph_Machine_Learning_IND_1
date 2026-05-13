from __future__ import annotations

import time
from pathlib import Path
import random
import json
import copy
from typing import Dict, Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import typer
from loguru import logger
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve, precision_score, recall_score
from torch_geometric.datasets import UPFD
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import ToUndirected

from ..config import FIGURES_DIR, MODELS_DIR, PROCESSED_DATA_DIR
from .upfd_model import UPFDNet

app = typer.Typer()


def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total_correct = 0
    total_examples = 0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = model(batch.x, batch.edge_index, batch.batch)
            pred = logits.argmax(dim=-1)
            total_correct += int((pred == batch.y.view(-1).long()).sum())
            total_examples += batch.num_graphs
    return total_correct / max(1, total_examples)


def collect_predictions(model: torch.nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    y_true = []
    y_pred = []
    y_score = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = model(batch.x, batch.edge_index, batch.batch)
            probs = logits.exp()
            pred = probs.argmax(dim=-1)
            score = probs[:, 1] if probs.size(1) > 1 else probs[:, 0]
            y_true.extend(batch.y.view(-1).long().cpu().tolist())
            y_pred.extend(pred.cpu().tolist())
            y_score.extend(score.cpu().tolist())
    return np.asarray(y_true), np.asarray(y_pred), np.asarray(y_score)


def plot_training_loss(losses: list[float], output_path: Path, title: str) -> None:
    plt.figure(figsize=(8, 4))
    plt.plot(range(1, len(losses) + 1), losses, marker="o")
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("Avg Loss")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def _build_dataloaders(root: Path, name: str, feature: str, batch_size: int, transform=None):
    if transform is None:
        transform = ToUndirected()
    train_ds = UPFD(root=str(root), name=name, feature=feature, split="train", transform=transform)
    val_ds = UPFD(root=str(root), name=name, feature=feature, split="val", transform=transform)
    test_ds = UPFD(root=str(root), name=name, feature=feature, split="test", transform=transform)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)
    test_loader = DataLoader(test_ds, batch_size=batch_size)

    in_channels = train_ds.num_node_features
    num_classes = int(max(int(train_ds[i].y.max().item()) for i in range(len(train_ds)))) + 1
    return train_loader, val_loader, test_loader, in_channels, num_classes


def _train_for_config(
    config: Dict[str, Any],
    root: Path,
    name: str,
    feature: str,
    model_name: str,
    concat: bool,
    device: torch.device,
    epochs: int,
) -> Dict[str, Any]:
    batch_size = int(config.get("batch_size", 128))
    lr = float(config.get("lr", 1e-3))
    weight_decay = float(config.get("weight_decay", 1e-2))
    hidden_channels = int(config.get("hidden_channels", 128))
    dropout = float(config.get("dropout", 0.0))

    train_loader, val_loader, test_loader, in_channels, num_classes = _build_dataloaders(root, name, feature, batch_size)

    model = UPFDNet(
        model=model_name,
        in_channels=in_channels,
        hidden_channels=hidden_channels,
        out_channels=num_classes,
        concat=concat,
        dropout=dropout,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    epoch_losses: list[float] = []
    best_val = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_graphs = 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            out = model(batch.x, batch.edge_index, batch.batch)
            loss = F.nll_loss(out, batch.y.view(-1).long())
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * batch.num_graphs
            total_graphs += batch.num_graphs
        avg_loss = total_loss / max(1, total_graphs)
        epoch_losses.append(avg_loss)
        val_acc = evaluate(model, val_loader, device)
        if val_acc > best_val:
            best_val = val_acc
    return {"val_acc": best_val, "losses": epoch_losses, "model_state": model.state_dict(), "config": config}


def _random_search(
    root: Path,
    name: str,
    feature: str,
    model_name: str,
    concat: bool,
    device: torch.device,
    param_grid: Dict[str, list],
    n_trials: int = 5,
    trial_epochs: int = 5,
) -> Dict[str, Any]:
    trials = []
    for t in range(n_trials):
        sample = {k: random.choice(v) for k, v in param_grid.items()}
        logger.info(f"Trial {t+1}/{n_trials} sample: {sample}")
        res = _train_for_config(sample, root, name, feature, model_name, concat, device, epochs=trial_epochs)
        trials.append(res)
        logger.info(f"Trial {t+1} val_acc={res['val_acc']:.4f}")

    best = max(trials, key=lambda r: r["val_acc"]) if trials else None
    return {"trials": trials, "best": best}


@app.command()
def main(
    root: Path = typer.Option(PROCESSED_DATA_DIR / "UPFD", help="UPFD dataset root"),
    name: str = typer.Option("gossipcop", help="UPFD graph set (politifact|gossipcop)"),
    feature: str = typer.Option("bert", help="Node feature (profile|spacy|bert|content)"),
    model_name: str = typer.Option("SAGE", help="Conv type (GCN|GAT|SAGE)"),
    concat: bool = typer.Option(True, help="Concatenate root-news features with pooled graph features"),
    epochs: int = typer.Option(20, help="Epochs"),
    batch_size: int = typer.Option(128, help="Batch size"),
    lr: float = typer.Option(1e-3, help="Learning rate"),
    weight_decay: float = typer.Option(1e-2, help="Weight decay"),
    hidden_channels: int = typer.Option(128, help="Hidden channels"),
    dropout: float = typer.Option(0.0, help="Dropout probability"),
    device_idx: int = typer.Option(0, help="GPU index (-1 for CPU)"),
    model_dir: Path = typer.Option(MODELS_DIR, help="Directory for checkpoints"),
    hp_tune: bool = typer.Option(True, help="Run lightweight random-search hyperparameter tuning"),
    tune_trials: int = typer.Option(5, help="Number of random trials for tuning"),
    tune_epochs: int = typer.Option(20, help="Number of epochs to run per tuning trial"),
) -> None:
    if device_idx >= 0 and torch.cuda.is_available():
        device = torch.device(f"cuda:{device_idx}")
        torch.cuda.set_device(device_idx)
    elif torch.cuda.is_available():
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")
    logger.info(f"Using device: {device}")

    # Default param grid for lightweight random search
    param_grid = {
        "lr": [1e-2, 1e-3, 5e-4],
        "weight_decay": [1e-2, 1e-3, 1e-4],
        "hidden_channels": [64, 128, 256],
        "dropout": [0.0, 0.2, 0.5],
        "batch_size": [64, 128, 256],
    }

    model_dir.mkdir(parents=True, exist_ok=True)

    if hp_tune:
        logger.info("Starting lightweight hyperparameter random-search")
        result = _random_search(root, name, feature, model_name, concat, device, param_grid, n_trials=tune_trials, trial_epochs=tune_epochs)
        best = result.get("best")
        if best is None:
            logger.warning("No trials completed successfully")
        else:
            best_config = best["config"]
            best_val = best["val_acc"]
            logger.success(f"Best trial val_acc={best_val:.4f} | config={best_config}")
            # Save best config
            cfg_path = model_dir / f"hp_best_{name}_{feature}.json"
            try:
                with open(cfg_path, "w") as fh:
                    json.dump({"best_val": best_val, "config": best_config}, fh, indent=2)
                logger.info(f"Saved best hyperparameter config to {cfg_path}")
            except Exception as exc:
                logger.error(f"Failed to save best config: {exc}")
            # Train final model with best config for full epochs
            logger.info("Training final model with best config for full epochs")
            final_cfg = copy.deepcopy(best_config)
            # merge user-provided values if any
            final_cfg.setdefault("lr", lr)
            final_cfg.setdefault("weight_decay", weight_decay)
            final_cfg.setdefault("hidden_channels", hidden_channels)
            final_cfg.setdefault("dropout", dropout)
            final_cfg.setdefault("batch_size", batch_size)

            train_res = _train_for_config(final_cfg, root, name, feature, model_name, concat, device, epochs=epochs)
            # save final model
            out_path = model_dir / f"upfd_{name}_{feature}_{model_name.lower()}_best.pth"
            try:
                torch.save(train_res["model_state"], out_path)
                logger.info(f"Saved final model to {out_path}")
            except Exception as exc:
                logger.error(f"Failed to save final model: {exc}")

            # Evaluate and plot using final model state (we'll reload a model instance to evaluate)
            train_loader, val_loader, test_loader, in_channels, num_classes = _build_dataloaders(root, name, feature, int(final_cfg.get("batch_size", batch_size)))
            model = UPFDNet(
                model=model_name,
                in_channels=in_channels,
                hidden_channels=int(final_cfg.get("hidden_channels", hidden_channels)),
                out_channels=num_classes,
                concat=concat,
                dropout=float(final_cfg.get("dropout", dropout)),
            ).to(device)
            model.load_state_dict(train_res["model_state"])

            test_acc = evaluate(model, test_loader, device)
            logger.success(f"Test accuracy (final): {test_acc:.4f}")

            FIGURES_DIR.mkdir(parents=True, exist_ok=True)
            loss_path = FIGURES_DIR / f"upfd_{name}_{feature}_{model_name.lower()}_loss.png"
            plot_training_loss(train_res["losses"], loss_path, title=f"UPFD Training Loss ({name} | {feature} | {model_name})")
            logger.info(f"Saved training loss plot to {loss_path}")

            y_true, y_pred, y_score = collect_predictions(model, test_loader, device)
            cm = confusion_matrix(y_true, y_pred)
            cm_path = FIGURES_DIR / f"upfd_{name}_{feature}_{model_name.lower()}_confusion.png"
            plt.figure(figsize=(5, 4))
            plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
            plt.title("Confusion Matrix")
            plt.colorbar()
            tick_marks = np.arange(cm.shape[0])
            plt.xticks(tick_marks)
            plt.yticks(tick_marks)
            plt.xlabel("Predicted label")
            plt.ylabel("True label")
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    plt.text(j, i, format(cm[i, j], "d"), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
            plt.tight_layout()
            plt.savefig(cm_path, dpi=150)
            plt.close()
            logger.info(f"Saved confusion matrix to {cm_path}")

            precision, recall, _ = precision_recall_curve(y_true, y_score)
            ap = average_precision_score(y_true, y_score)
            pr_path = FIGURES_DIR / f"upfd_{name}_{feature}_{model_name.lower()}_pr_curve.png"
            plt.figure(figsize=(6, 5))
            plt.plot(recall, precision, label=f"AP={ap:.3f}")
            plt.xlabel("Recall")
            plt.ylabel("Precision")
            plt.title("Precision-Recall Curve")
            plt.legend(loc="best")
            plt.grid(alpha=0.3)
            plt.tight_layout()
            plt.savefig(pr_path, dpi=150)
            plt.close()
            logger.info(f"Saved precision-recall curve to {pr_path}")

            logger.info(f"Test precision: {precision_score(y_true, y_pred, zero_division=0):.4f}")
            logger.info(f"Test recall: {recall_score(y_true, y_pred, zero_division=0):.4f}")
        return

    # Normal training flow (no hyperparameter tuning)
    train_loader, val_loader, test_loader, in_channels, num_classes = _build_dataloaders(root, name, feature, batch_size)

    model = UPFDNet(
        model=model_name,
        in_channels=in_channels,
        hidden_channels=hidden_channels,
        out_channels=num_classes,
        concat=concat,
        dropout=dropout,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    epoch_losses: list[float] = []
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        total_loss = 0.0
        total_graphs = 0

        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            out = model(batch.x, batch.edge_index, batch.batch)
            loss = F.nll_loss(out, batch.y.view(-1).long())
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item()) * batch.num_graphs
            total_graphs += batch.num_graphs

        avg_loss = total_loss / max(1, total_graphs)
        epoch_losses.append(avg_loss)
        train_acc = evaluate(model, train_loader, device)
        val_acc = evaluate(model, val_loader, device)
        logger.info(
            f"Epoch {epoch}/{epochs} | loss={avg_loss:.4f} | train_acc={train_acc:.4f} | val_acc={val_acc:.4f} | time={time.time() - t0:.1f}s"
        )

    out_path = model_dir / f"upfd_{name}_{feature}_{model_name.lower()}.pth"
    torch.save(model.state_dict(), out_path)
    logger.info(f"Saved final model to {out_path}")

    test_acc = evaluate(model, test_loader, device)
    logger.success(f"Test accuracy: {test_acc:.4f}")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    loss_path = FIGURES_DIR / f"upfd_{name}_{feature}_{model_name.lower()}_loss.png"
    plot_training_loss(epoch_losses, loss_path, title=f"UPFD Training Loss ({name} | {feature} | {model_name})")
    logger.info(f"Saved training loss plot to {loss_path}")

    y_true, y_pred, y_score = collect_predictions(model, test_loader, device)

    cm = confusion_matrix(y_true, y_pred)
    cm_path = FIGURES_DIR / f"upfd_{name}_{feature}_{model_name.lower()}_confusion.png"
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(cm.shape[0])
    plt.xticks(tick_marks)
    plt.yticks(tick_marks)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], "d"), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.tight_layout()
    plt.savefig(cm_path, dpi=150)
    plt.close()
    logger.info(f"Saved confusion matrix to {cm_path}")

    precision, recall, _ = precision_recall_curve(y_true, y_score)
    ap = average_precision_score(y_true, y_score)
    pr_path = FIGURES_DIR / f"upfd_{name}_{feature}_{model_name.lower()}_pr_curve.png"
    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision, label=f"AP={ap:.3f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend(loc="best")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(pr_path, dpi=150)
    plt.close()
    logger.info(f"Saved precision-recall curve to {pr_path}")

    logger.info(f"Test precision: {precision_score(y_true, y_pred, zero_division=0):.4f}")
    logger.info(f"Test recall: {recall_score(y_true, y_pred, zero_division=0):.4f}")


if __name__ == "__main__":
    app()
