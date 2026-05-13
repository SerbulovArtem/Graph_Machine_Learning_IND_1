from pathlib import Path
import math

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
from loguru import logger
import typer
from pyvis.network import Network

from src.config import FIGURES_DIR, PROCESSED_DATA_DIR

app = typer.Typer()

@app.command()
def main(
    input_path: Path = PROCESSED_DATA_DIR / "ICEWS22/dataset.tab",
    svg_output_path: Path = FIGURES_DIR / "geopolitical_graph.svg",
    html_output_path: Path = FIGURES_DIR / "geopolitical_graph_interactive.html"
):
    logger.info("Зчитування даних...")
    df = pd.read_csv(input_path, sep='\t')
    
    # Визначаємо колонки (заміни на свої, якщо вони інші)
    source_col = 'Source Name' if 'Source Name' in df.columns else df.columns[0]
    target_col = 'Target Name' if 'Target Name' in df.columns else df.columns[2]

    # 1. Агрегація
    logger.info("Агрегація ребер...")
    edges = df.groupby([source_col, target_col]).size().reset_index(name='weight')
    top_edges = edges.sort_values(by='weight', ascending=False).head(200)

    # 2. Побудова базового графа
    G_full = nx.from_pandas_edgelist(
        top_edges, source=source_col, target=target_col, edge_attr='weight', create_using=nx.Graph()
    )

    G = G_full

    # Топ-вузли для міток
    node_degrees = dict(G.degree)
    top_nodes = set(sorted(node_degrees, key=node_degrees.get, reverse=True))

    # === ЛОГУВАННЯ КІЛЬКОСТІ ВУЗЛІВ ТА РЕБЕР ===
    logger.info(f"Загальна кількість вузлів у графі: {G.number_of_nodes()}")
    logger.info(f"Загальна кількість ребер у графі: {G.number_of_edges()}")

    # ==========================================
    # ГЕНЕРАЦІЯ СТАТИЧНОГО SVG
    # ==========================================
    logger.info("Малюємо SVG...")
    plt.figure(figsize=(24, 24))
    
    pos = nx.spring_layout(G, k=1.0, iterations=100, seed=42)
    node_sizes = [node_degrees[n] * 150 + 300 for n in G.nodes()]
    edge_weights = [math.log(G[u][v]['weight'] + 1) for u, v in G.edges()]

    nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color='#3498db', edgecolors='white', alpha=0.9)
    nx.draw_networkx_edges(G, pos, width=edge_weights, alpha=0.5, edge_color='#7f8c8d')
    
    labels = {n: n for n in G.nodes() if n in top_nodes}
    nx.draw_networkx_labels(G, pos, labels=labels, font_size=11, font_weight='bold', 
                            bbox=dict(facecolor='white', edgecolor='none', alpha=0.7, pad=2))

    plt.axis('off')
    plt.savefig(svg_output_path, format="svg", bbox_inches="tight", transparent=True)
    plt.close()
    logger.success("SVG згенеровано успішно!")

    # ==========================================
    # ГЕНЕРАЦІЯ ІНТЕРАКТИВНОГО HTML (PYVIS)
    # ==========================================
    logger.info("Малюємо інтерактивний Pyvis...")
    try:
        net = Network(height='900px', width='100%', bgcolor='#1a1a1a', font_color='white', notebook=False)
        
        for node in G.nodes():
            degree = node_degrees[node]
            
            # === НОВЕ: Рахуємо сумарну кількість подій для вузла ===
            # Параметр weight='weight' каже NetworkX просумувати ваги всіх ребер, що входять/виходять з вузла
            total_events = G.degree(node, weight='weight')
            
            size = degree * 2 + 10 
            label_text = node if node in top_nodes else " "
            
            # === ОНОВЛЕНА ПІДКАЗКА ===
            hover_text = f"{node}\nУнікальних зв'язків з країнами: {degree}\nСумарна кількість подій: {total_events}"
            
            net.add_node(node, size=size, title=hover_text, label=label_text, color='#3498db')

        for u, v, data in G.edges(data=True):
            w = math.log(data['weight'] + 1)
            net.add_edge(u, v, value=w, title=f"Кількість подій: {data['weight']}", color='#7f8c8d')

        net.force_atlas_2based(gravity=-50, central_gravity=0.01, spring_length=100, spring_strength=0.08)
        
        net.save_graph(str(html_output_path))
        logger.success(f"HTML згенеровано успішно! Відкрий {html_output_path} у браузері.")
    except ImportError:
        logger.error("Встанови pyvis: pip install pyvis")

if __name__ == "__main__":
    app()