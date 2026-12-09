"""Resource budget of a model in its C form.

Per node the header stores: float value (4 B), int8 feature (1 B), two uint16
children (4 B) and one default-direction byte (1 B) = 10 B, plus 2 B per tree root.
The loop needs no heap and a constant, small stack.
"""
from __future__ import annotations

import argparse

from .trees import Forest, load

BYTES_PER_NODE = 4 + 1 + 2 + 2 + 1
BYTES_PER_TREE = 2


def budget(forest: Forest) -> dict:
    depths = forest.depths()
    return {
        "trees": forest.n_trees,
        "nodes": forest.n_nodes,
        "max_depth": max(depths),
        "flash_bytes": forest.n_nodes * BYTES_PER_NODE + forest.n_trees * BYTES_PER_TREE + 4,
        "max_comparisons": sum(depths),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Flash and comparisons of an XGBoost JSON model in C form")
    ap.add_argument("model")
    for k, v in budget(load(ap.parse_args().model)).items():
        print(f"{k:16s} {v}")


if __name__ == "__main__":
    main()
