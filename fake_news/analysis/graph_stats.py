"""Graph statistics utilities for UPFD graphs.

Provides functions to compute per-graph statistics (avg degree, clustering,
size, density, shortest-path on largest CC, etc.) and to aggregate them
separately for fake and real graphs in an UPFD split.

Usage examples:
    from fake_news.analysis.graph_stats import analyze_dataset
    df = analyze_dataset(root='data/processed/UPFD', name='gossipcop', feature='bert', split='train', max_graphs=200)
    print(df.groupby('label_name').mean())
"""
from pathlib import Path
from typing import Dict, List, Optional

import networkx as nx
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.datasets import UPFD
from torch_geometric.utils import to_networkx


def compute_graph_stats(data: Data) -> Dict:
    """Compute classic graph statistics for a single PyG ``Data`` object.

    Returns a dict with: num_nodes, num_edges, avg_degree, degree_std,
    avg_clustering, transitivity, n_components, largest_cc_size,
    avg_shortest_path, diameter, density, max_bfs_width, bfs_depth, width_ratio,
    max_degree, max_eigenvector_centrality, max_pagerank, assortativity.
    """
    # Convert to networkx (undirected) for easy metrics
    G = to_networkx(data, to_undirected=True)

    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()

    # Degrees
    if n_nodes > 0:
        degs = np.array([d for _, d in G.degree()])
        avg_degree = float(degs.mean())
        degree_std = float(degs.std())
        max_degree = float(degs.max())
    else:
        avg_degree = float('nan')
        degree_std = float('nan')
        max_degree = float('nan')

    # Clustering
    if n_nodes > 0:
        clustering = nx.clustering(G)
        avg_clustering = float(np.mean(list(clustering.values())))
    else:
        avg_clustering = float('nan')

    trans = nx.transitivity(G) if n_nodes > 0 else float('nan')

    # Connected components and shortest paths on largest CC
    comps = list(nx.connected_components(G))
    n_comps = len(comps)
    largest_cc = max(comps, key=len) if comps else set()
    largest_cc_size = len(largest_cc)

    avg_shortest_path = float('nan')
    diameter = float('nan')
    if largest_cc_size > 1:
        sub = G.subgraph(largest_cc)
        try:
            avg_shortest_path = float(nx.average_shortest_path_length(sub))
        except Exception:
            avg_shortest_path = float('nan')
        try:
            diameter = float(nx.diameter(sub))
        except Exception:
            diameter = float('nan')

    density = nx.density(G) if n_nodes > 0 else float('nan')

    max_bfs_width = float('nan')
    bfs_depth = float('nan')
    width_ratio = float('nan')
    if n_nodes > 0:
        root = max(G.degree(), key=lambda item: item[1])[0]
        frontier_sizes = []
        visited = {root}
        current_level = {root}
        while current_level:
            frontier_sizes.append(len(current_level))
            next_level = set()
            for node in current_level:
                for neighbor in G.neighbors(node):
                    if neighbor not in visited:
                        visited.add(neighbor)
                        next_level.add(neighbor)
            current_level = next_level
        if frontier_sizes:
            max_bfs_width = float(max(frontier_sizes))
            bfs_depth = float(len(frontier_sizes) - 1)
            width_ratio = float(max_bfs_width / n_nodes)

    # Centrality metrics
    max_eigenvector_centrality = float('nan')
    if largest_cc_size > 1:
        try:
            sub = G.subgraph(largest_cc)
            eigvec = nx.eigenvector_centrality(sub, max_iter=1000)
            max_eigenvector_centrality = float(max(eigvec.values())) if eigvec else float('nan')
        except Exception:
            max_eigenvector_centrality = float('nan')

    max_pagerank = float('nan')
    if n_nodes > 0:
        try:
            pagerank = nx.pagerank(G, max_iter=1000)
            max_pagerank = float(max(pagerank.values())) if pagerank else float('nan')
        except Exception:
            max_pagerank = float('nan')

    # Assortativity
    assortativity = float('nan')
    if n_nodes > 1:
        try:
            assortativity = float(nx.degree_assortativity_coefficient(G))
        except Exception:
            assortativity = float('nan')

    return {
        'num_nodes': n_nodes,
        'num_edges': n_edges,
        'avg_degree': avg_degree,
        'degree_std': degree_std,
        'avg_clustering': avg_clustering,
        'transitivity': trans,
        'n_components': n_comps,
        'largest_cc_size': largest_cc_size,
        'avg_shortest_path': avg_shortest_path,
        'diameter': diameter,
        'density': density,
        'max_bfs_width': max_bfs_width,
        'bfs_depth': bfs_depth,
        'width_ratio': width_ratio,
        'max_degree': max_degree,
        'max_eigenvector_centrality': max_eigenvector_centrality,
        'max_pagerank': max_pagerank,
        'assortativity': assortativity,
    }




def create_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """Create summary aggregation table grouped by label (fake vs real).

    Parameters:
    - df: DataFrame with per-graph stats (output of analyze_dataset)

    Returns a summary DataFrame with one row per label (fake, real) and
    statistics (mean, std, min, max, median) for each numeric metric column.
    """
    if df.empty:
        return pd.DataFrame()

    # Select only numeric columns (exclude metadata)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    exclude_cols = {'index', 'label'}
    numeric_cols = [c for c in numeric_cols if c not in exclude_cols]

    summary_rows = []
    for label_name in df['label_name'].unique():
        subset = df[df['label_name'] == label_name][numeric_cols]
        if len(subset) > 0:
            row = {'label_name': label_name}
            for col in numeric_cols:
                col_data = subset[col].dropna()
                if len(col_data) > 0:
                    row[f"{col}_mean"] = float(col_data.mean())
                    row[f"{col}_std"] = float(col_data.std())
                    row[f"{col}_min"] = float(col_data.min())
                    row[f"{col}_max"] = float(col_data.max())
                    row[f"{col}_median"] = float(col_data.median())
                else:
                    row[f"{col}_mean"] = float('nan')
                    row[f"{col}_std"] = float('nan')
                    row[f"{col}_min"] = float('nan')
                    row[f"{col}_max"] = float('nan')
                    row[f"{col}_median"] = float('nan')
            summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    return summary_df


def analyze_dataset(root: str = 'data/processed/UPFD', name: str = 'gossipcop', feature: str = 'bert',
                    split: Optional[str] = 'train', max_graphs: Optional[int] = None,
                    save_csv: Optional[str] = None, save_summary: Optional[str] = None) -> pd.DataFrame:
    """Analyze graphs in an UPFD dataset split and return a DataFrame.

    Parameters:
    - root, name, feature: forwarded to ``UPFD`` loader.
    - split: 'train', 'val', 'test' or None. When provided, loads that split.
    - max_graphs: if set, limits how many graphs to process (useful for smoke tests).
    - save_csv: if provided, path to write the per-graph CSV.
    - save_summary: if provided, path to write the summary CSV (mean/std by label).

    Returns a pandas DataFrame with one row per graph and computed stats.
    """
    ds_args = dict(root=str(root), name=name, feature=feature)
    if split is not None:
        ds_args['split'] = split

    dataset = UPFD(**ds_args)

    rows: List[dict] = []
    for i, data in enumerate(dataset):
        if max_graphs is not None and i >= max_graphs:
            break

        label = int(data.y.item()) if (hasattr(data, 'y') and data.y is not None) else -1
        label_name = {0: 'fake', 1: 'real'}.get(label, str(label))

        stats = compute_graph_stats(data)
        row = {
            'dataset': name,
            'split': split if split is not None else 'all',
            'index': i,
            'label': label,
            'label_name': label_name,
        }
        row.update(stats)
        rows.append(row)

    df = pd.DataFrame(rows)

    if save_csv:
        Path(save_csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_csv, index=False)

    # Create and save summary table
    summary_df = create_summary_table(df)
    if save_summary:
        Path(save_summary).parent.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(save_summary, index=False)
    
    # Print concise summary
    if not df.empty:
        print(f'\n=== Per-Graph Statistics ({len(df)} graphs) ===')
        print('By label (mean ± std):')
        numeric_cols = ['num_nodes', 'num_edges', 'avg_degree', 'diameter', 'avg_shortest_path', 
                       'bfs_depth', 'max_bfs_width', 'max_degree', 'max_eigenvector_centrality', 
                       'max_pagerank', 'avg_clustering', 'assortativity']
        numeric_cols = [c for c in numeric_cols if c in df.columns]
        summary = df.groupby('label_name')[numeric_cols].agg(['mean', 'std'])
        print(summary)
        if not summary_df.empty:
            print(f'\n=== Summary Table (saved to {save_summary}) ===')
            print(summary_df)
    else:
        print('No graphs processed.')

    return df


if __name__ == '__main__':
    # Simple CLI for quick runs when executed directly
    import argparse

    parser = argparse.ArgumentParser(description='Analyze UPFD graphs and compute classic graph statistics')
    parser.add_argument('--root', type=str, default='data/processed/UPFD')
    parser.add_argument('--name', type=str, default='gossipcop')
    parser.add_argument('--feature', type=str, default='bert')
    parser.add_argument('--split', type=str, default='train')
    parser.add_argument('--max', type=int, default=-1, help='Max graphs to process (-1 for all)')
    parser.add_argument('--out', type=str, default=None, help='Optional CSV output path')
    parser.add_argument('--save-summary', action='store_true', help='Save summary table (mean/std by label)')
    parser.add_argument('--plot', action='store_true', help='Generate and save plots after analysis')
    parser.add_argument('--plot-dir', type=str, default='data/analysis/upfd/plots', help='Directory to save plots')

    args = parser.parse_args()
    max_graphs = None if args.max is None or args.max <= 0 else args.max
    default_out = args.out
    if default_out is None:
        default_out = Path('data/analysis/upfd') / f"{args.name}_{args.split}.csv"

    summary_out = None
    if args.save_summary:
        summary_out = Path('data/analysis/upfd') / f"{args.name}_{args.split}_summary.csv"

    df = analyze_dataset(root=args.root, name=args.name, feature=args.feature, split=args.split, 
                        max_graphs=max_graphs, save_csv=str(default_out), save_summary=str(summary_out) if summary_out else None)

    if args.plot and not df.empty:
        try:
            from .plot_stats import plot_and_save
        except Exception:
            # relative import fallback
            from fake_news.analysis.plot_stats import plot_and_save

        out_dir = Path(args.plot_dir) / args.name / args.split
        saved = plot_and_save(df, out_dir=str(out_dir), prefix=f"{args.name}_{args.split}_")
        print('Saved plots:')
        for p in saved:
            print('  ', p)
