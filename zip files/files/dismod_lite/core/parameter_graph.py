"""
ParameterGraph: directed graph of DisMod parameter dependencies.

Visualise which parameters depend on which others.
"""

import io
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from core.equation_registry import EQUATIONS


class ParameterGraph:

    # Colour scheme: solvable params vs required inputs
    SOLVABLE_COLOR = "#4C9BE8"
    REQUIRED_COLOR = "#E87B4C"
    EDGE_COLOR     = "#555555"

    def __init__(self):
        self.graph = nx.DiGraph()
        self._build()

    def _build(self):
        for param, rule in EQUATIONS.items():
            if rule["inputs"] is None:
                self.graph.add_node(param)
                continue
            for dep in rule["inputs"]:
                self.graph.add_edge(dep, param)

    def dependencies(self, parameter: str):
        """Return immediate dependencies of a parameter."""
        return list(self.graph.predecessors(parameter))

    def plot(self, figsize=(9, 6)) -> plt.Figure:
        """
        Render the dependency graph and return a matplotlib Figure.

        Nodes are coloured by role:
            blue  = derivable via an equation
            orange = must be supplied externally
        """
        solvable = {p for p, r in EQUATIONS.items() if r["inputs"] is not None}
        required = set(self.graph.nodes) - solvable

        node_colors = [
            self.SOLVABLE_COLOR if n in solvable else self.REQUIRED_COLOR
            for n in self.graph.nodes
        ]

        fig, ax = plt.subplots(figsize=figsize)
        pos = nx.spring_layout(self.graph, seed=42, k=1.8)

        nx.draw_networkx(
            self.graph,
            pos=pos,
            ax=ax,
            node_color=node_colors,
            node_size=2800,
            font_size=9,
            font_color="white",
            font_weight="bold",
            edge_color=self.EDGE_COLOR,
            arrows=True,
            arrowsize=20,
            connectionstyle="arc3,rad=0.1",
        )

        legend = [
            mpatches.Patch(color=self.SOLVABLE_COLOR, label="Derivable parameter"),
            mpatches.Patch(color=self.REQUIRED_COLOR,  label="Must be supplied"),
        ]
        ax.legend(handles=legend, loc="lower left", fontsize=9)
        ax.set_title("DisMod-Lite Parameter Dependency Graph", fontsize=12, pad=14)
        ax.axis("off")
        fig.tight_layout()
        return fig

    def to_bytes(self, fmt="png", dpi=150) -> bytes:
        """Render the graph to raw bytes (for embedding in reports)."""
        fig = self.plot()
        buf = io.BytesIO()
        fig.savefig(buf, format=fmt, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        return buf.read()
