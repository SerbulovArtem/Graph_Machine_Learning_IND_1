"""Plotting utilities for graph statistics DataFrames.

Functions expect a DataFrame as returned by `analyze_dataset`.
Produces histogram and boxplot comparisons between labels (`fake` vs `real`).
"""
from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
try:
    import seaborn as sns
except Exception:
    sns = None
import pandas as pd


LABEL_ORDER = ['real', 'fake']
LABEL_PALETTE = {
    'real': '#1f77b4',
    'fake': '#f1c40f',
}


def plot_degree_hist(df: pd.DataFrame, column: str = 'avg_degree', save_path: Optional[str] = None):
    """Plot histogram of per-graph average degree (or other numeric column).

    If `save_path` is provided, the figure is saved and the path is returned.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    if sns is not None:
        sns.histplot(
            data=df,
            x=column,
            hue='label_name',
            hue_order=LABEL_ORDER,
            palette=LABEL_PALETTE,
            kde=False,
            bins=30,
            ax=ax,
            alpha=0.7,
        )
    else:
        # fallback to matplotlib: plot per-label histograms
        labels = [label for label in LABEL_ORDER if label in set(df['label_name'].unique())]
        for lbl in labels:
            vals = df.loc[df['label_name'] == lbl, column].dropna()
            ax.hist(vals, bins=30, alpha=0.6, label=str(lbl), color=LABEL_PALETTE.get(lbl))
        ax.legend()
    ax.set_title(f'Distribution of {column} by label')
    ax.set_xlabel(column)
    ax.set_ylabel('Count')

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches='tight')
        plt.close(fig)
        return save_path
    return fig


def plot_boxplots(df: pd.DataFrame, columns: List[str] = ('avg_degree', 'avg_clustering'), save_path: Optional[str] = None):
    """Create boxplots for selected numeric columns comparing labels.

    Returns saved path or the figure object.
    """
    num = len(columns)
    fig, axes = plt.subplots(1, num, figsize=(5 * num, 5))
    if num == 1:
        axes = [axes]

    for ax, col in zip(axes, columns):
        if sns is not None:
            sns.boxplot(
                data=df,
                x='label_name',
                y=col,
                order=LABEL_ORDER,
                palette=LABEL_PALETTE,
                ax=ax,
            )
        else:
            # fallback: use pandas boxplot
            df.boxplot(column=col, by='label_name', ax=ax)
        ax.set_title(f'{col} by label')

    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches='tight')
        plt.close(fig)
        return save_path
    return fig


def plot_and_save(df: pd.DataFrame, out_dir: str, prefix: str = '') -> List[str]:
    """Generate default plots and save them to `out_dir` using `prefix`.

    Returns list of saved file paths.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    hist_path = out_dir / f"{prefix}avg_degree_hist.png"
    bp_path = out_dir / f"{prefix}boxplots.png"
    width_hist_path = out_dir / f"{prefix}max_bfs_width_hist.png"

    p1 = plot_degree_hist(df, column='avg_degree', save_path=str(hist_path))
    saved.append(p1)
    p2 = plot_boxplots(df, columns=['avg_degree', 'avg_clustering'], save_path=str(bp_path))
    saved.append(p2)
    if 'max_bfs_width' in df.columns:
        p3 = plot_degree_hist(df, column='max_bfs_width', save_path=str(width_hist_path))
        saved.append(p3)
    return saved
