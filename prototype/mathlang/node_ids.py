"""Stable 3-digit node labels (``n000``..``n999``) for MECH-V1.5-R5.

The model-visible diagnostic block only carries a fixed-width node label, never
the raw IR node id.  Labels are assigned by depth-first order from the root, so
the same tree snapshot always yields the same mapping.

Depth-first assignment is append-stable for the rollback engine: ``add_node``
always appends to a parent's ``children_ids``, which places new nodes after all
existing siblings and their subtrees.  Existing nodes therefore keep their
labels when the tree only grows by append.
"""

from __future__ import annotations

from collections.abc import Mapping

from .intent_ir import IntentTree

LABEL_LIMIT = 1000


def assign_node_ids(tree: IntentTree) -> dict[str, str]:
    """Map every IR node id to ``n000``..``n999`` in deterministic DFS order."""

    mapping: dict[str, str] = {}
    for index, node in enumerate(tree.walk()):
        if index >= LABEL_LIMIT:
            raise ValueError(
                f"tree has more than {LABEL_LIMIT} nodes; labels overflow n999"
            )
        mapping[node.id] = f"n{index:03d}"
    if len(mapping) != len(tree.nodes):
        raise ValueError("node label assignment did not cover every node")
    return mapping


def node_label(node_ids: Mapping[str, str], node_id: str) -> str:
    """Return the fixed-width label for ``node_id`` or raise if unmapped."""

    try:
        return node_ids[node_id]
    except KeyError as exc:
        raise KeyError(f"node {node_id!r} has no assigned label") from exc
