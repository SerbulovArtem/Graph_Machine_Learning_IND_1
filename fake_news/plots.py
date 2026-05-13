from pathlib import Path
import re
import networkx as nx
from loguru import logger
import typer
from pyvis.network import Network

from .config import FIGURES_DIR, PROCESSED_DATA_DIR

app = typer.Typer()


@app.command()
def generate_upfd_graph(
    root: Path = typer.Option(PROCESSED_DATA_DIR / "UPFD", help="UPFD dataset root"),
    name: str = typer.Option("gossipcop", help="UPFD set name (politifact|gossipcop)"),
    feature: str = typer.Option("bert", help="Feature type (profile|spacy|bert|content)"),
    split: str = typer.Option("train", help="Split to load (train|val|test)"),
    graph_idx: int = typer.Option(1, help="Index of graph to visualize"),
    output_name: str = typer.Option("upfd_graph", help="Output HTML name (no extension)"),
) -> None:
    """Load a single UPFD graph and generate an interactive PyVis HTML."""
    try:
        from torch_geometric.datasets import UPFD
    except Exception as exc:
        logger.error("torch_geometric is required to load UPFD: %s", exc)
        raise

    logger.info(f"Loading UPFD dataset: {name} | feature={feature} | split={split}")
    dataset = UPFD(root=str(root), name=name, feature=feature, split=split)
    if graph_idx < 0 or graph_idx >= len(dataset):
        raise IndexError(f"graph_idx {graph_idx} out of range [0, {len(dataset)})")

    data = dataset[graph_idx]
    graph_label = int(data.y.item()) if getattr(data, "y", None) is not None else -1
    graph_label_name = {0: "fake", 1: "real"}.get(graph_label, f"class {graph_label}")
    edge_index = data.edge_index

    root_node = 0
    if edge_index is not None:
        out_degrees = {}
        src_nodes = edge_index[0].tolist()
        for node in src_nodes:
            out_degrees[node] = out_degrees.get(node, 0) + 1
        if out_degrees:
            root_node = max(out_degrees, key=out_degrees.get)

    # Convert to NetworkX graph
    try:
        from torch_geometric.utils import to_networkx

        G_nx = to_networkx(data, to_undirected=True)
    except Exception:
        # Fallback: build from edge_index
        G_nx = nx.DiGraph()
        num_nodes = data.num_nodes if hasattr(data, "num_nodes") else (data.x.size(0) if hasattr(data, "x") else 0)
        for n in range(num_nodes):
            G_nx.add_node(n)
        edge_index = data.edge_index
        if edge_index is not None:
            src = edge_index[0].tolist()
            dst = edge_index[1].tolist()
            for u, v in zip(src, dst):
                G_nx.add_edge(int(u), int(v))

    html_output_path = FIGURES_DIR / f"{output_name}_{graph_idx}_{graph_label_name}.html"
    html_output_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"Converting graph (nodes={G_nx.number_of_nodes()}, edges={G_nx.number_of_edges()}) to PyVis")
    net = Network(height="900px", width="100%", bgcolor="#1a1a1a", directed=True)
    net.heading = f"UPFD {name} | split={split} | graph label: {graph_label_name} ({graph_label})"

    node_degrees = dict(G_nx.degree)
    top_nodes = set(sorted(node_degrees, key=node_degrees.get, reverse=True)[:50])

    for node in G_nx.nodes():
        degree = node_degrees.get(node, 0)
        role = "NEWS" if node == root_node else "USER"
        label = f"{role}: {node}" if node in top_nodes or node == root_node else " "
        net.add_node(
            int(node),
            label=label,
            title=f"Graph label: {graph_label_name} ({graph_label})\nRole: {role}\nNode: {node}\nDegree: {degree}",
            size=max(8, degree),
            color="#ffb703" if node == root_node else "#8ecae6",
        )

    for u, v, data_edge in G_nx.edges(data=True):
        net.add_edge(int(u), int(v))

    net.set_options('{"physics": {"forceAtlas2Based": {"gravitationalConstant": -50}}}')
    net.save_graph(str(html_output_path))

    heading_block = rf"<center>\s*<h1>{re.escape(net.heading)}</h1>\s*</center>"
    html_text = html_output_path.read_text(encoding="utf-8")
    html_text, removed_count = re.subn(heading_block, "", html_text, count=1, flags=re.DOTALL)
    if removed_count:
        html_output_path.write_text(html_text, encoding="utf-8")

    logger.success(f"Saved UPFD graph HTML: {html_output_path}")


if __name__ == "__main__":
    app()
