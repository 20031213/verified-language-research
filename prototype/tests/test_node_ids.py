from __future__ import annotations

import unittest

from mathlang.intent_ir import FormalHint, IntentNode, IntentTree, SourceSpan
from mathlang.node_ids import LABEL_LIMIT, assign_node_ids, node_label


def _span() -> SourceSpan:
    return SourceSpan(
        doc_id="fake", start_line=1, start_col=1, end_line=1, end_col=2,
        text="x", synthetic=True,
    )


def _node(node_id: str, parent_id: str | None = None) -> IntentNode:
    return IntentNode(
        id=node_id,
        kind="claim",
        role=node_id,
        summary=node_id,
        source_span=_span(),
        formal_hint=FormalHint(),
        parent_id=parent_id,
    )


def build_tree(*nodes: IntentNode) -> IntentTree:
    mapping = {node.id: node for node in nodes}
    for node in nodes:
        if node.parent_id is not None:
            mapping[node.parent_id].children_ids.append(node.id)
    return IntentTree(root_id=nodes[0].id, nodes=mapping)


class NodeLabelTests(unittest.TestCase):
    def test_labels_follow_depth_first_order_from_root(self) -> None:
        tree = build_tree(
            _node("root"),
            _node("a", "root"),
            _node("a1", "a"),
            _node("b", "root"),
        )
        labels = assign_node_ids(tree)
        self.assertEqual(
            labels,
            {"root": "n000", "a": "n001", "a1": "n002", "b": "n003"},
        )

    def test_assignment_is_deterministic(self) -> None:
        tree = build_tree(_node("root"), _node("child", "root"))
        self.assertEqual(assign_node_ids(tree), assign_node_ids(tree))

    def test_append_only_growth_keeps_existing_labels(self) -> None:
        tree = build_tree(_node("root"), _node("child", "root"))
        before = assign_node_ids(tree)
        tree.add_node(_node("grandchild", "child"))
        after = assign_node_ids(tree)
        self.assertEqual(after["root"], before["root"])
        self.assertEqual(after["child"], before["child"])
        self.assertEqual(after["grandchild"], "n002")

    def test_overflow_beyond_n999_is_rejected(self) -> None:
        root = _node("root")
        children = [_node(f"c{index}", "root") for index in range(LABEL_LIMIT)]
        root.children_ids = [child.id for child in children]
        nodes = {item.id: item for item in [root, *children]}
        tree = IntentTree(root_id="root", nodes=nodes)
        with self.assertRaisesRegex(ValueError, "overflow n999"):
            assign_node_ids(tree)

    def test_missing_label_raises(self) -> None:
        with self.assertRaises(KeyError):
            node_label({"root": "n000"}, "unknown")


if __name__ == "__main__":
    unittest.main()
