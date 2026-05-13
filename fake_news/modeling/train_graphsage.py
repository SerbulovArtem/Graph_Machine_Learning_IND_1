from __future__ import annotations

from pathlib import Path
import time
from typing import Optional, Dict, Any
import random
import json
import copy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import torch
import torch.nn.functional as F
import typer
from loguru import logger
from torch_geometric.loader import DataLoader
from torch_geometric.datasets import UPFD

from ..config import MODELS_DIR, PROCESSED_DATA_DIR, FIGURES_DIR
from .graphsage import GraphSAGEClassifier

app = typer.Typer()


def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out = model(batch.x, batch.edge_index, batch.batch)
            preds = out.argmax(dim=1)
            target = batch.y.view(-1).long()
            correct += int((preds == target).sum())
            total += target.size(0)
    return correct / max(1, total)


def predict_on_loader(model: torch.nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    y_trues = []
    y_preds = []
    y_scores = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out = model(batch.x, batch.edge_index, batch.batch)
            probs = torch.softmax(out, dim=1)
            preds = out.argmax(dim=1).cpu().numpy()
            scores = probs[:, 1].cpu().numpy() if probs.size(1) > 1 else probs[:, 0].cpu().numpy()
            target = batch.y.view(-1).long().cpu().numpy()

            y_trues.extend(target.tolist())
            y_preds.extend(preds.tolist())
            y_scores.extend(scores.tolist())

    return np.array(y_trues), np.array(y_preds), np.array(y_scores)


def _build_dataloaders(root: Path, name: str, feature: str, split_train: str, split_val: str, split_test: str, batch_size: int):
    train_ds = UPFD(root=str(root), name=name, feature=feature, split=split_train)
    val_ds = UPFD(root=str(root), name=name, feature=feature, split=split_val)
    test_ds = UPFD(root=str(root), name=name, feature=feature, split=split_test)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    in_channels = train_ds.num_node_features
    max_label = 0
    for ds in (train_ds, val_ds):
        try:
            for data in ds:
                lab = int(data.y.item())
                if lab > max_label:
                    max_label = lab
        except Exception:
            continue
    num_classes = int(max_label) + 1
    return train_loader, val_loader, test_loader, in_channels, num_classes


def _train_for_config(
    config: Dict[str, Any],
    root: Path,
    name: str,
    feature: str,
    split_train: str,
    split_val: str,
    split_test: str,
    device: torch.device,
    epochs: int,
) -> Dict[str, Any]:
    batch_size = int(config.get("batch_size", 16))
    lr = float(config.get("lr", 1e-3))
    hidden = int(config.get("hidden", 128))

    train_loader, val_loader, test_loader, in_channels, num_classes = _build_dataloaders(
        root, name, feature, split_train, split_val, split_test, batch_size
    )

    model = GraphSAGEClassifier(in_channels=in_channels, hidden_channels=hidden, num_classes=num_classes)
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    epoch_losses: list[float] = []
    best_val = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            out = model(batch.x, batch.edge_index, batch.batch)
            target = batch.y.view(-1).long()
            loss = F.cross_entropy(out, target)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())

        avg_loss = total_loss / max(1, len(train_loader))
        epoch_losses.append(avg_loss)
        val_acc = evaluate(model, val_loader, device)
        if val_acc > best_val:
            best_val = val_acc

    return {"val_acc": best_val, "losses": epoch_losses, "model_state": model.state_dict(), "config": config}


def _random_search(
    root: Path,
    name: str,
    feature: str,
    split_train: str,
    split_val: str,
    split_test: str,
    device: torch.device,
    param_grid: Dict[str, list],
    n_trials: int = 5,
    trial_epochs: int = 5,
) -> Dict[str, Any]:
    trials = []
    for t in range(n_trials):
        sample = {k: random.choice(v) for k, v in param_grid.items()}
        logger.info(f"Trial {t+1}/{n_trials} sample: {sample}")
        res = _train_for_config(sample, root, name, feature, split_train, split_val, split_test, device, epochs=trial_epochs)
        trials.append(res)
        logger.info(f"Trial {t+1} val_acc={res['val_acc']:.4f}")

    best = max(trials, key=lambda r: r["val_acc"]) if trials else None
    return {"trials": trials, "best": best}



@app.command()
def main(
    root: Path = typer.Option(PROCESSED_DATA_DIR / "UPFD", help="UPFD dataset root"),
    name: str = typer.Option("gossipcop", help="UPFD name (politifact|gossipcop)"),
    feature: str = typer.Option("bert", help="Node feature (profile|spacy|bert|content)"),
    split_train: str = typer.Option("train", help="Train split"),
    split_val: str = typer.Option("val", help="Validation split"),
    split_test: str = typer.Option("test", help="Test split"),
    epochs: int = typer.Option(20, help="Epochs"),
    batch_size: int = typer.Option(16, help="Batch size"),
    lr: float = typer.Option(1e-3, help="Learning rate"),
    hidden: int = typer.Option(128, help="Hidden dim"),
    device_idx: int = typer.Option(0, help="GPU index (-1 for CPU)"),
    model_dir: Path = typer.Option(MODELS_DIR, help="Directory to save models"),
    hp_tune: bool = typer.Option(True, help="Run lightweight random-search hyperparameter tuning"),
    tune_trials: int = typer.Option(5, help="Number of random trials for tuning"),
    tune_epochs: int = typer.Option(20, help="Number of epochs to run per tuning trial"),
) -> None:
    device = torch.device(f"cuda:{device_idx}" if device_idx >= 0 and torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Default param grid for lightweight random search
    param_grid = {
        "lr": [1e-2, 1e-3, 5e-4],
        "hidden": [64, 128, 256],
        "batch_size": [8, 16, 32],
    }

    model_dir.mkdir(parents=True, exist_ok=True)

    if hp_tune:
        logger.info("Starting lightweight hyperparameter random-search")
        result = _random_search(root, name, feature, split_train, split_val, split_test, device, param_grid, n_trials=tune_trials, trial_epochs=tune_epochs)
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
            final_cfg.setdefault("lr", lr)
            final_cfg.setdefault("hidden", hidden)
            final_cfg.setdefault("batch_size", batch_size)

            train_res = _train_for_config(final_cfg, root, name, feature, split_train, split_val, split_test, device, epochs=epochs)
            # save final model
            out_path = model_dir / f"graphsage_{name}_{feature}_best.pth"
            try:
                torch.save(train_res["model_state"], out_path)
                logger.info(f"Saved final model to {out_path}")
            except Exception as exc:
                logger.error(f"Failed to save final model: {exc}")

            # Evaluate and plot using final model state
            train_loader, val_loader, test_loader, in_channels, num_classes = _build_dataloaders(
                root, name, feature, split_train, split_val, split_test, int(final_cfg.get("batch_size", batch_size))
            )
            model = GraphSAGEClassifier(in_channels=in_channels, hidden_channels=int(final_cfg.get("hidden", hidden)), num_classes=num_classes)
            model.to(device)
            model.load_state_dict(train_res["model_state"])

            test_acc = evaluate(model, test_loader, device)
            logger.success(f"Test accuracy (final): {test_acc:.4f}")

            FIGURES_DIR.mkdir(parents=True, exist_ok=True)
            loss_path = FIGURES_DIR / f"graphsage_{name}_{feature}_loss.png"
            plt.figure(figsize=(8, 4))
            plt.plot(range(1, len(train_res["losses"]) + 1), train_res["losses"], marker="o")
            plt.title(f"Training Loss ({name} | {feature})")
            plt.xlabel("Epoch")
            plt.ylabel("Avg Loss")
            plt.grid(alpha=0.3)
            plt.tight_layout()
            plt.savefig(loss_path, dpi=150)
            plt.close()
            logger.info(f"Saved training loss plot to {loss_path}")

            try:
                from sklearn.metrics import confusion_matrix, precision_recall_curve, average_precision_score, precision_score, recall_score

                y_true, y_pred, y_score = predict_on_loader(model, test_loader, device)

                cm = confusion_matrix(y_true, y_pred)
                cm_path = FIGURES_DIR / f"graphsage_{name}_{feature}_confusion.png"
                plt.figure(figsize=(5, 4))
                plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
                plt.title("Confusion Matrix")
                plt.colorbar()
                tick_marks = np.arange(len(np.unique(y_true)))
                plt.xticks(tick_marks)
                plt.yticks(tick_marks)
                plt.ylabel("True label")
                plt.xlabel("Predicted label")
                for i in range(cm.shape[0]):
                    for j in range(cm.shape[1]):
                        plt.text(j, i, format(cm[i, j], "d"), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
                plt.tight_layout()
                plt.savefig(cm_path, dpi=150)
                plt.close()
                logger.info(f"Saved confusion matrix to {cm_path}")

                precision, recall, _ = precision_recall_curve(y_true, y_score)
                ap = average_precision_score(y_true, y_score)
                pr_path = FIGURES_DIR / f"graphsage_{name}_{feature}_pr_curve.png"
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

                prec = precision_score(y_true, y_pred, zero_division=0)
                rec = recall_score(y_true, y_pred, zero_division=0)
                logger.info(f"Test precision: {prec:.4f} | Test recall: {rec:.4f}")
            except ModuleNotFoundError:
                logger.warning("sklearn not installed — skipping confusion matrix and PR curve generation")
            except Exception as exc:
                logger.error(f"Failed to compute/save evaluation figures: {exc}")
        return

    # Normal training flow (no hyperparameter tuning)
    train_ds = UPFD(root=str(root), name=name, feature=feature, split=split_train)
    val_ds = UPFD(root=str(root), name=name, feature=feature, split=split_val)
    test_ds = UPFD(root=str(root), name=name, feature=feature, split=split_test)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    in_channels = train_ds.num_node_features

    # determine number of classes robustly from dataset labels
    max_label = 0
    for ds in (train_ds, val_ds):
        try:
            for data in ds:
                lab = int(data.y.item())
                if lab > max_label:
                    max_label = lab
        except Exception:
            continue

    num_classes = int(max_label) + 1

    model = GraphSAGEClassifier(in_channels=in_channels, hidden_channels=hidden, num_classes=num_classes)
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    model_dir.mkdir(parents=True, exist_ok=True)
    out_path = model_dir / f"graphsage_{name}_{feature}.pth"

    # we'll save the model from the final epoch
    epoch_losses: list[float] = []
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            out = model(batch.x, batch.edge_index, batch.batch)
            target = batch.y.view(-1).long()
            loss = F.cross_entropy(out, target)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())

        avg_loss = total_loss / max(1, len(train_loader))
        epoch_losses.append(avg_loss)
        val_acc = evaluate(model, val_loader, device)
        logger.info(f"Epoch {epoch}/{epochs} | loss={avg_loss:.4f} | val_acc={val_acc:.4f} | time={time.time()-t0:.1f}s")

        # no per-epoch checkpointing; keep last-epoch weights

    logger.success("Training complete. Saved final model and evaluating on test set.")

    # Save final-epoch model
    try:
        torch.save(model.state_dict(), out_path)
        logger.info(f"Saved final model to {out_path}")
    except Exception as exc:
        logger.error(f"Failed to save final model: {exc}")

    # Evaluate final model on test split
    try:
        test_acc = evaluate(model, test_loader, device)
        logger.success(f"Test accuracy (final model): {test_acc:.4f}")
    except Exception as exc:
        logger.error(f"Failed to evaluate on test split: {exc}")

    # Create FIGURES_DIR
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Save training loss curve
    try:
        loss_path = FIGURES_DIR / f"graphsage_{name}_{feature}_loss.png"
        plt.figure(figsize=(8, 4))
        plt.plot(range(1, len(epoch_losses) + 1), epoch_losses, marker="o")
        plt.title(f"Training Loss ({name} | {feature})")
        plt.xlabel("Epoch")
        plt.ylabel("Avg Loss")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(loss_path, dpi=150)
        plt.close()
        logger.info(f"Saved training loss plot to {loss_path}")
    except Exception as exc:
        logger.error(f"Failed to save training loss plot: {exc}")

    # Compute and save confusion matrix and PR curve on test set
    try:
        from sklearn.metrics import confusion_matrix, precision_recall_curve, average_precision_score, precision_score, recall_score

        y_true, y_pred, y_score = predict_on_loader(model, test_loader, device)

        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        cm_path = FIGURES_DIR / f"graphsage_{name}_{feature}_confusion.png"
        plt.figure(figsize=(5, 4))
        plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        plt.title("Confusion Matrix")
        plt.colorbar()
        tick_marks = np.arange(len(np.unique(y_true)))
        plt.xticks(tick_marks)
        plt.yticks(tick_marks)
        plt.ylabel("True label")
        plt.xlabel("Predicted label")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j, i, format(cm[i, j], "d"), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
        plt.tight_layout()
        plt.savefig(cm_path, dpi=150)
        plt.close()
        logger.info(f"Saved confusion matrix to {cm_path}")

        # Precision-Recall curve
        precision, recall, _ = precision_recall_curve(y_true, y_score)
        ap = average_precision_score(y_true, y_score)
        pr_path = FIGURES_DIR / f"graphsage_{name}_{feature}_pr_curve.png"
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
        logger.info(f"Saved precision-recall curve to {pr_path} (AP={ap:.3f})")

        # Log precision/recall scores
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        logger.info(f"Test precision: {prec:.4f} | Test recall: {rec:.4f}")
    except ModuleNotFoundError:
        logger.warning("sklearn not installed — skipping confusion matrix and PR curve generation")
    except Exception as exc:
        logger.error(f"Failed to compute/save evaluation figures: {exc}")


if __name__ == "__main__":
    app()
