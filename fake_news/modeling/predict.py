from pathlib import Path
from typing import Optional, Dict, Any, Tuple
import random

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger
from tqdm import tqdm
import typer
from torch_geometric.datasets import UPFD
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import ToUndirected
from torch_geometric.utils import to_networkx
import networkx as nx
from pyvis.network import Network
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

from ..config import MODELS_DIR, PROCESSED_DATA_DIR, FIGURES_DIR
from .upfd_model import UPFDNet

app = typer.Typer()

# Label palette (fake: red, real: green)
LABEL_PALETTE = {
    "fake": "#e74c3c",      # Red
    "real": "#27ae60",      # Green
}


def load_model(model_path: Path, model_name: str, in_channels: int, hidden_channels: int, num_classes: int, concat: bool, dropout: float, device: torch.device) -> UPFDNet:
    """Load trained model from checkpoint."""
    model = UPFDNet(
        model=model_name,
        in_channels=in_channels,
        hidden_channels=hidden_channels,
        out_channels=num_classes,
        concat=concat,
        dropout=dropout,
    ).to(device)
    
    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
    
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    logger.info(f"Loaded model from {model_path}")
    return model


def _normalize_scores(scores: torch.Tensor) -> torch.Tensor:
    """Min-max normalize scores to [0, 1]."""
    if scores.numel() == 0:
        return scores
    min_val = scores.min()
    max_val = scores.max()
    if torch.isclose(max_val, min_val):
        return torch.full_like(scores, 0.5)
    return (scores - min_val) / (max_val - min_val)


def predict_single_graph(
    model: torch.nn.Module,
    data,
    device: torch.device,
) -> Tuple[Dict[str, Any], Dict[int, float]]:
    """Get prediction, confidence, and node saliency for a single graph.

    Node importance is computed as the gradient norm of the predicted class
    score with respect to each node's input features.
    """
    batch = data.to(device)
    if batch.batch is None:
        batch.batch = torch.zeros(batch.num_nodes, dtype=torch.long, device=device)

    x = batch.x.detach().clone().requires_grad_(True)
    batch.x = x

    model.zero_grad(set_to_none=True)
    logits = model(batch.x, batch.edge_index, batch.batch)
    logits = logits.view(-1)
    probs = torch.softmax(logits, dim=0)
    pred_label = int(logits.argmax(dim=-1).item())
    confidence = float(probs[pred_label].item())

    score = logits[pred_label]
    score.backward(retain_graph=False)
    node_grads = batch.x.grad
    if node_grads is None:
        importance = torch.zeros(batch.num_nodes, device=device)
    else:
        importance = node_grads.abs().mean(dim=1)
    importance = _normalize_scores(importance).detach().cpu()

    label_map = {0: "fake", 1: "real"}
    prediction = {
        "label": label_map.get(pred_label, "unknown"),
        "confidence": confidence,
        "pred_id": pred_label,
    }
    node_importance = {int(node_idx): float(score.item()) for node_idx, score in enumerate(importance)}
    return prediction, node_importance


def visualize_prediction(
    data,
    prediction: Dict[str, Any],
    node_importance: Dict[int, float],
    output_path: Path,
    graph_idx: int,
    true_label: Optional[str] = None,
) -> None:
    """Create interactive HTML visualization with prediction overlay."""
    G = to_networkx(data, to_undirected=True)

    # Create PyVis network
    net = Network(directed=False, height="750px", width="100%", notebook=False)
    
    pred_label = prediction["label"]
    confidence = prediction["confidence"]
    color = LABEL_PALETTE.get(pred_label, "#95a5a6")
    
    # Add nodes with size proportional to saliency
    for node in G.nodes():
        importance = node_importance.get(node, 0.0)
        size = 10 + importance * 30  # Size between 10 and 40
        net.add_node(
            node,
            label=str(node),
            title=f"Node {node} (saliency: {importance:.2f})",
            size=size,
            color=color,
        )
    
    # Add edges
    for source, target in G.edges():
        net.add_edge(source, target, color="#bdc3c7", width=1.0)
    
    # Save HTML visualization
    output_path.parent.mkdir(parents=True, exist_ok=True)
    net.write_html(str(output_path))
    logger.info(f"Saved prediction visualization to {output_path}")


def visualize_batch_predictions(
    root: Path,
    name: str,
    feature: str,
    split: str,
    model: torch.nn.Module,
    device: torch.device,
    output_dir: Path,
    n_samples: int = 10,
    include_true_labels: bool = True,
) -> None:
    """Visualize predictions for N random graphs from a split."""
    transform = ToUndirected()
    dataset = UPFD(root=str(root), name=name, feature=feature, split=split, transform=transform)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Sample random indices
    indices = random.sample(range(len(dataset)), min(n_samples, len(dataset)))
    
    logger.info(f"Visualizing {len(indices)} predictions from {name}/{split}")
    
    for idx in tqdm(indices, desc=f"Visualizing {name}/{split}"):
        data = dataset[idx]
        true_label_id = int(data.y.item())
        true_label = "fake" if true_label_id == 0 else "real"
        
        # Get prediction
        prediction, node_importance = predict_single_graph(model, data, device)
        
        # Visualize
        output_file = output_dir / f"{name}_{split}_graph_{idx}_{prediction['label']}.html"
        visualize_prediction(
            data,
            prediction,
            node_importance,
            output_file,
            graph_idx=idx,
            true_label=true_label if include_true_labels else None,
        )


@app.command()
def main(
    root: Path = typer.Option(PROCESSED_DATA_DIR / "UPFD", help="UPFD dataset root"),
    name: str = typer.Option("gossipcop", help="UPFD name (politifact|gossipcop)"),
    feature: str = typer.Option("bert", help="Node feature (profile|spacy|bert|content)"),
    split: str = typer.Option("test", help="Dataset split (train|val|test)"),
    model_path: Path = typer.Option(MODELS_DIR / "upfd_gossipcop_bert_sage.pth", help="Path to trained model"),
    model_name: str = typer.Option("SAGE", help="Model type (GCN|GAT|SAGE)"),
    hidden_channels: int = typer.Option(128, help="Hidden channels"),
    concat: bool = typer.Option(True, help="Concat features flag"),
    dropout: float = typer.Option(0.0, help="Dropout"),
    device_idx: int = typer.Option(0, help="GPU index (-1 for CPU)"),
    output_dir: Path = typer.Option(FIGURES_DIR / "predictions", help="Output directory for visualizations"),
    n_samples: int = typer.Option(10, help="Number of graphs to visualize"),
    show_true_labels: bool = typer.Option(True, help="Show true labels in visualization"),
) -> None:
    """Predict on UPFD dataset and visualize results with interactive graphs."""
    
    device = torch.device(f"cuda:{device_idx}" if device_idx >= 0 and torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # Load dataset to get input channels and num classes
    transform = ToUndirected()
    dataset = UPFD(root=str(root), name=name, feature=feature, split=split, transform=transform)
    
    in_channels = dataset.num_node_features
    num_classes = int(max(int(dataset[i].y.max().item()) for i in range(len(dataset)))) + 1
    
    # Load model
    model = load_model(
        model_path,
        model_name=model_name,
        in_channels=in_channels,
        hidden_channels=hidden_channels,
        num_classes=num_classes,
        concat=concat,
        dropout=dropout,
        device=device,
    )
    
    # Visualize batch predictions
    visualize_batch_predictions(
        root=root,
        name=name,
        feature=feature,
        split=split,
        model=model,
        device=device,
        output_dir=output_dir,
        n_samples=n_samples,
        include_true_labels=show_true_labels,
    )
    
    logger.success(f"Predictions saved to {output_dir}")


if __name__ == "__main__":
    app()
