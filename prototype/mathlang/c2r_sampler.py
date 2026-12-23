"""C2R same-item legal joint-pair sampling (MECH-V1.5-R5, §4.4).

The C2R arm must stay *same-task* and *legal*: it may only inject a diagnosis
that the frozen S1 table would actually produce for one of the current task's
own nodes, never a cross-task or structurally impossible reason/strategy pair.

The exact R5 random policy implemented here:

1. From the current task's real nodes, keep those with at least one legal
   ``(reason, strategy)`` joint pair.  Sample one node uniformly from that pool.
   An empty pool records ``random_pool_empty`` and never borrows from another
   task.
2. For that node, follow S1 execution order (``MECHANISM_REASON_CODES``) and
   compute every legal, finally-executable ``(reason, strategy)`` pair.
3. Sample one *joint pair* uniformly.  Reason and strategy are never drawn
   independently, so illegal combinations cannot appear.
4. The caller keeps the real original diagnosis; the sampler only echoes it.
5. Record node pool, joint-pair pool, pool sizes, seed and
   ``candidate_source=same_item_valid``.
6. If the sampled pair equals C2's real prediction, record
   ``random_collision=1`` and keep the sample; never resample.

The module is pure: no model calls, no network, no global RNG.  Reproducibility
comes solely from ``seed`` plus the (deterministic) depth-first node order.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Iterable

from .critic_rollback import RollbackPolicy
from .diagnosis_policy import MECHANISM_REASON_CODES, primary_reason_code, strategy_set
from .intent_ir import IntentNode, IntentTree

CANDIDATE_SOURCE = "same_item_valid"
STATUS_SAMPLED = "sampled"
STATUS_POOL_EMPTY = "random_pool_empty"


def _enabled_strategies(policy: RollbackPolicy) -> dict[str, bool]:
    return {
        "A": policy.allow_parent_rollback,
        "B": policy.allow_decomposition,
        "C": policy.allow_reelaboration,
    }


def legal_joint_pairs(
    node: IntentNode, policy: RollbackPolicy
) -> tuple[tuple[str, str], ...]:
    """Return every legal, finally-executable ``(reason, strategy)`` pair.

    Pairs follow S1 execution order.  The strategy is what the frozen table
    finally produces for the reason on this node (default column, prescribed
    fallback, or the system's forced ``C``); a pair whose final strategy the
    policy disables is dropped, because it would not be executable.
    """

    enabled = _enabled_strategies(policy)
    pairs: list[tuple[str, str]] = []
    for reason_code in MECHANISM_REASON_CODES:
        strategies = strategy_set(reason_code, node, policy)
        if not strategies:
            continue
        strategy = strategies[0]
        if not enabled[strategy]:
            continue
        pairs.append((reason_code, strategy))
    return tuple(pairs)


def eligible_nodes(tree: IntentTree, policy: RollbackPolicy) -> tuple[str, ...]:
    """Node ids with at least one legal joint pair, in deterministic tree order."""

    return tuple(
        node.id
        for node in tree.walk()
        if legal_joint_pairs(node, policy)
    )


@dataclass(frozen=True)
class C2RSample:
    """One C2R draw plus the audit record required by §4.4 step 5."""

    status: str
    seed: int
    node_id: str | None
    reason_code: str | None
    strategy: str | None
    node_pool: tuple[str, ...]
    joint_pair_pool: tuple[tuple[str, str], ...]
    candidate_source: str
    random_collision: bool
    c2_diagnosis: tuple[str, str] | None = None

    @property
    def node_pool_size(self) -> int:
        return len(self.node_pool)

    @property
    def joint_pair_pool_size(self) -> int:
        return len(self.joint_pair_pool)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "seed": self.seed,
            "node_id": self.node_id,
            "reason_code": self.reason_code,
            "strategy": self.strategy,
            "node_pool": list(self.node_pool),
            "node_pool_size": self.node_pool_size,
            "joint_pair_pool": [
                {"reason_code": reason, "strategy": strategy}
                for reason, strategy in self.joint_pair_pool
            ],
            "joint_pair_pool_size": self.joint_pair_pool_size,
            "candidate_source": self.candidate_source,
            "random_collision": self.random_collision,
            "c2_diagnosis": (
                None
                if self.c2_diagnosis is None
                else {
                    "reason_code": self.c2_diagnosis[0],
                    "strategy": self.c2_diagnosis[1],
                }
            ),
        }


def _collides(
    reason_code: str,
    strategy: str,
    c2_diagnosis: tuple[str, str] | None,
) -> bool:
    if c2_diagnosis is None:
        return False
    c2_reason = primary_reason_code(c2_diagnosis[0])
    return reason_code == c2_reason and strategy == c2_diagnosis[1]


def sample_same_item_random(
    tree: IntentTree,
    policy: RollbackPolicy,
    *,
    seed: int,
    c2_diagnosis: tuple[str, str] | None = None,
) -> C2RSample:
    """Draw one legal same-item random ``(node, reason, strategy)`` diagnosis.

    ``c2_diagnosis`` is C2's real ``(reason, strategy)`` for the current
    candidate; it is used only to record collisions and to prove the sample is
    preserved rather than resampled.  It never changes the draw.
    """

    node_pool = eligible_nodes(tree, policy)
    if not node_pool:
        return C2RSample(
            status=STATUS_POOL_EMPTY,
            seed=seed,
            node_id=None,
            reason_code=None,
            strategy=None,
            node_pool=(),
            joint_pair_pool=(),
            candidate_source=CANDIDATE_SOURCE,
            random_collision=False,
            c2_diagnosis=c2_diagnosis,
        )

    rng = random.Random(seed)

    # Stage 1: node uniform over the eligible pool.
    node_id = node_pool[rng.randrange(len(node_pool))]
    pair_pool = legal_joint_pairs(tree.nodes[node_id], policy)

    # Stage 2: joint pair uniform.  One draw chooses the whole pair, so reason
    # and strategy can never be combined independently.
    reason_code, strategy = pair_pool[rng.randrange(len(pair_pool))]

    return C2RSample(
        status=STATUS_SAMPLED,
        seed=seed,
        node_id=node_id,
        reason_code=reason_code,
        strategy=strategy,
        node_pool=node_pool,
        joint_pair_pool=pair_pool,
        candidate_source=CANDIDATE_SOURCE,
        random_collision=_collides(reason_code, strategy, c2_diagnosis),
        c2_diagnosis=c2_diagnosis,
    )


def sample_many(
    tree: IntentTree,
    policy: RollbackPolicy,
    *,
    seeds: Iterable[int],
    c2_diagnosis: tuple[str, str] | None = None,
) -> list[C2RSample]:
    """Convenience wrapper for audit sweeps; keeps per-seed independence."""

    return [
        sample_same_item_random(tree, policy, seed=seed, c2_diagnosis=c2_diagnosis)
        for seed in seeds
    ]
