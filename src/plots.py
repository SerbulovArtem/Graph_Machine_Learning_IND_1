from pathlib import Path
import math
import torch
import torch_geometric 
import networkx as nx
from loguru import logger
import typer
from pyvis.network import Network

from src.config import FIGURES_DIR, PROCESSED_DATA_DIR

app = typer.Typer()

def load_id_map(filepath: Path) -> dict[int, str]:
    id_map = {}
    if not filepath.exists():
        logger.warning(f"Mapping file not found: {filepath}")
        return id_map
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) == 2:
                name, idx = parts[0], int(parts[1])
                id_map[idx] = name
    return id_map

def load_train_graph_data(train_pt_file: Path):
    if not train_pt_file.exists():
        raise FileNotFoundError(f"Missing train graph file: {train_pt_file}.")
    data_obj = torch.load(train_pt_file, weights_only=False)
    data = data_obj[0] if isinstance(data_obj, (list, tuple)) else data_obj
    return data

@app.command()
def generate_graph(
    # Базові шляхи залишаємо як є
    data_file: Path = typer.Option(PROCESSED_DATA_DIR / "ICEWS18/processed/train.pt", help="Path to .pt file (train, valid, or test)"),
    entity_file: Path = typer.Option(PROCESSED_DATA_DIR / "ICEWS18/entity2id.txt", help="Path to entities dict"),
    relation_file: Path = typer.Option(PROCESSED_DATA_DIR / "ICEWS18/relation2id.txt", help="Path to relations dict"),
    
    # --- НОВІ ПАРАМЕТРИ CLI ---
    output_name: str = typer.Option("baseline_graph", help="Name of the output HTML file (without extension)"),
    start_day: int = typer.Option(0, help="Start day of the time window"),
    end_day: int = typer.Option(10, help="End day of the time window"),
    min_conflict: int = typer.Option(1, help="Minimum weight for conflict edges to be displayed"),
    min_coop: int = typer.Option(1, help="Minimum weight for cooperation edges to be displayed"),
) -> None:
    """Universal graph generator for ICEWS data slices."""
    
    html_output_path = FIGURES_DIR / f"{output_name}.html"
    
    logger.info("Loading semantic mappings...")
    entity_map = load_id_map(entity_file)
    relation_map = load_id_map(relation_file)

    logger.info(f"Loading graph data from local file: {data_file}")
    data = load_train_graph_data(data_file)

    logger.info(f"Sampling events for Time Window (day {start_day} to {end_day})...")
    
    # УНІВЕРСАЛЬНИЙ ЕКСТРАКТОР ДАНИХ
    if isinstance(data, dict):
        if "sub" in data:
            s_raw, t_raw, r_raw = data["sub"], data["obj"], data["rel"]
            time_raw = data.get("t", None)
        elif "edge_index" in data:
            s_raw, t_raw, r_raw = data["edge_index"][0], data["edge_index"][1], data["edge_type"]
            time_raw = data.get("t", None)
        else:
            raise ValueError(f"Unrecognized dictionary structure. Keys: {list(data.keys())}")
    elif hasattr(data, "sub") and data.sub is not None:
        s_raw, t_raw, r_raw = data.sub, data.obj, data.rel
        time_raw = getattr(data, "t", None)
    elif hasattr(data, "edge_index") and data.edge_index is not None:
        s_raw, t_raw, r_raw = data.edge_index[0], data.edge_index[1], data.edge_type
        time_raw = getattr(data, "t", None)
    else:
        raise ValueError(f"Unrecognized data structure. Type: {type(data)}")

    if time_raw is not None:
        mask = (time_raw >= start_day) & (time_raw <= end_day)
        sources = s_raw[mask].tolist() if torch.is_tensor(s_raw) else [s for s, m in zip(s_raw, mask) if m]
        targets = t_raw[mask].tolist() if torch.is_tensor(t_raw) else [t for t, m in zip(t_raw, mask) if m]
        relations = r_raw[mask].tolist() if torch.is_tensor(r_raw) else [r for r, m in zip(r_raw, mask) if m]
    else:
        logger.warning("No time tensor found. Cannot filter by day.")
        fallback_size = 2000
        sources = s_raw[:fallback_size].tolist() if torch.is_tensor(s_raw) else list(s_raw[:fallback_size])
        targets = t_raw[:fallback_size].tolist() if torch.is_tensor(t_raw) else list(t_raw[:fallback_size])
        relations = r_raw[:fallback_size].tolist() if torch.is_tensor(r_raw) else list(r_raw[:fallback_size])

    logger.info(f"Total events in window: {len(sources)}")

    # ФІЛЬТРАЦІЯ "ЧИСТИХ" КРАЇН
    clean_sources, clean_targets, clean_relations = [], [], []

    def is_macro_entity(entity_id):
        name = entity_map.get(entity_id, "")
        if not name or name.startswith("ID_") or "(" in name or ")" in name: 
            return False
        forbidden_words = ["Unidentified", "Multinational", "International", "Rebel", "Police", "Citizen"]
        if any(word in name for word in forbidden_words):
            return False
        return True

    for s, t, r in zip(sources, targets, relations):
        if is_macro_entity(s) and is_macro_entity(t):
            clean_sources.append(s)
            clean_targets.append(t)
            clean_relations.append(r)
            
    sources, targets, relations = clean_sources, clean_targets, clean_relations

    logger.info("Aggregating edges into MultiDiGraph...")
    G = nx.MultiDiGraph()
    for s, t, r in zip(sources, targets, relations):
        if G.has_edge(s, t, key=r):
            G[s][t][r]["weight"] += 1
        else:
            G.add_edge(s, t, key=r, weight=1, relation_id=r)

    conflict_keywords = [
        "military", "force", "attack", "threat", "protest", 
        "sanction", "fight", "weapon", "demand",
    ]

    # ЖОРСТКА ЧИСТКА ГРАФА
    edges_to_remove = []
    for u, v, k, data_edge in G.edges(keys=True, data=True):
        rel_id = data_edge["relation_id"]
        rel_name = relation_map.get(rel_id, "")
        is_conflict = any(word in rel_name.lower() for word in conflict_keywords)
        weight = data_edge["weight"]

        if is_conflict and weight < min_conflict:
            edges_to_remove.append((u, v, k))
        elif not is_conflict and weight < min_coop:
            edges_to_remove.append((u, v, k))

    G.remove_edges_from(edges_to_remove)
    G.remove_nodes_from(list(nx.isolates(G)))

    node_degrees = dict(G.degree)
    top_nodes = set(sorted(node_degrees, key=lambda n: node_degrees[n], reverse=True)[:50])

    logger.info(f"Final Nodes: {G.number_of_nodes()} | Final Edges: {G.number_of_edges()}")

    logger.info("Building Pyvis graph...")
    try:
        net = Network(height="900px", width="100%", bgcolor="#1a1a1a", directed=True, notebook=False)

        for node in G.nodes():
            degree = node_degrees[node]
            total_events = sum(d["weight"] for u, v, d in G.edges(data=True) if u == node or v == node)
            name = entity_map.get(node, f"ID_{node}")
            size = degree / 2
            
            hover_text = f"Entity: {name}\nID: {node}\nConnections: {degree}\nTotal events: {total_events}"
            net.add_node(int(node), size=size, title=hover_text, label=(name if node in top_nodes else " "), color="#95a5a6")

        for u, v, data_edge in G.edges(data=True):
            rel_id = data_edge["relation_id"]
            rel_name = relation_map.get(rel_id, f"Relation_{rel_id}")
            is_conflict = any(word in rel_name.lower() for word in conflict_keywords)

            edge_color = "#e74c3c" if is_conflict else "#2ecc71"
            w = math.log(data_edge["weight"] + 1)
            net.add_edge(int(u), int(v), id=f"{u}_{v}_{rel_id}", value=w, title=f"Relation: {rel_name}\nCount: {data_edge['weight']}", color=edge_color)

        net.set_options("""
        var options = {
          "edges": { "smooth": { "type": "curvedCW", "roundness": 0.2 } },
          "physics": {
            "forceAtlas2Based": { "gravitationalConstant": -120, "centralGravity": 0.01, "springLength": 250, "springConstant": 0.03 },
            "minVelocity": 1.0, "solver": "forceAtlas2Based",
            "stabilization": { "enabled": true, "iterations": 1000, "updateInterval": 100, "onlyDynamicEdges": false, "fit": true }
          }
        }
        """)

        html_output_path.parent.mkdir(parents=True, exist_ok=True)
        net.save_graph(str(html_output_path))
        logger.success(f"Interactive HTML saved: {html_output_path}")
    except ImportError:
        logger.error("Install pyvis first: pip install pyvis")

if __name__ == "__main__":
    app()