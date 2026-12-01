"""A small discrete Bayesian network, written from scratch.

A conditional probability table (CPT) is a numpy array with axes
``(parent_1, ..., parent_k, node)``; the last axis always sums to 1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class BayesNet:
    def __init__(
        self,
        states: dict[str, list[str]],
        parents: dict[str, list[str]],
        backoff: dict[str, list[str]] | None = None,
    ):
        """``backoff`` maps a node to its parents ordered from most to least
        informative (any parents left out are appended). When fitting, a rare
        parent combination is smoothed toward the table that conditions on the
        first parents only, which is itself smoothed toward a table with fewer
        parents, and so on down to the node's marginal."""
        undefined = {p for ps in parents.values() for p in ps} - set(parents)
        if undefined:
            raise ValueError(f"parents that are not nodes: {sorted(undefined)}")
        self.parents = {n: list(ps) for n, ps in parents.items()}
        self.states = {n: list(states[n]) for n in parents}
        self.backoff = {n: list(sub) for n, sub in (backoff or {}).items()}
        for n, sub in self.backoff.items():
            if not set(sub) <= set(self.parents[n]) or len(set(sub)) != len(sub):
                raise ValueError(f"backoff parents of {n!r} must be a subset of its parents, without repeats")
        self.order = self._topological_order()
        self.cpts: dict[str, np.ndarray] = {}

    # ------------------------------------------------------------ structure
    def _topological_order(self) -> list[str]:
        remaining = {n: set(ps) for n, ps in self.parents.items()}
        order: list[str] = []
        while remaining:
            ready = [n for n, ps in remaining.items() if not ps]
            if not ready:
                raise ValueError(f"graph has a cycle among {sorted(remaining)}")
            for n in ready:
                order.append(n)
                del remaining[n]
            for ps in remaining.values():
                ps.difference_update(ready)
        return order

    def edges(self) -> list[tuple[str, str]]:
        return [(p, n) for n in self.order for p in self.parents[n]]

    def children(self, node: str) -> list[str]:
        return [n for n in self.order if node in self.parents[n]]

    def ancestors(self, nodes) -> set[str]:
        """The nodes themselves plus everything upstream of them."""
        seen: set[str] = set()
        stack = list(nodes)
        while stack:
            n = stack.pop()
            if n not in seen:
                seen.add(n)
                stack.extend(self.parents[n])
        return seen

    def relevant_nodes(self, nodes) -> list[str]:
        """Ancestral set in topological order. Any other node is barren: summing
        it out gives 1, so inference can ignore it."""
        keep = self.ancestors(nodes)
        return [n for n in self.order if n in keep]

    def markov_blanket(self, node: str) -> list[str]:
        """Parents, children and the children's other parents. Given its blanket,
        a node is independent of every other variable in the network."""
        blanket = set(self.parents[node])
        for child in self.children(node):
            blanket.add(child)
            blanket.update(self.parents[child])
        blanket.discard(node)
        return sorted(blanket)

    # ------------------------------------------------------------- learning
    def encode(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        """State labels -> integer codes for every node."""
        out: dict[str, np.ndarray] = {}
        for node in self.order:
            index = {s: i for i, s in enumerate(self.states[node])}
            col = df[node].map(index)
            if col.isna().any():
                bad = sorted(set(df.loc[col.isna(), node].astype(str)))
                raise ValueError(f"column {node!r} has values outside {self.states[node]}: {bad[:5]}")
            out[node] = col.to_numpy(dtype=np.int64)
        return out

    def fit(self, df: pd.DataFrame, alpha: float = 2.0) -> "BayesNet":
        """Maximum-likelihood CPTs with a Dirichlet prior.

        The prior has total weight ``alpha``. By default it is centred on the
        node's own (add-one smoothed) marginal, so parent combinations that were
        never seen fall back to the marginal instead of a uniform guess. For
        nodes listed in ``self.backoff`` smoothing is hierarchical: the prior
        for the full table is the smoothed table over all but the last parent,
        whose prior is the smoothed table over all but the last two, and so on.
        A rare combination therefore falls back to what the data says about its
        most informative parents instead of to the overall marginal.
        """
        codes = self.encode(df)
        for node in self.order:
            k = self.card(node)
            pa = self.parents[node]
            shape = tuple(self.card(p) for p in pa) + (k,)
            counts = np.zeros(shape)
            np.add.at(counts, tuple(codes[p] for p in pa) + (codes[node],), 1.0)
            marginal = np.bincount(codes[node], minlength=k) + 1.0
            marginal /= marginal.sum()
            prior = marginal
            if node in self.backoff:
                chain = self.backoff[node] + [p for p in pa if p not in self.backoff[node]]
                for j in range(1, len(chain)):
                    kept = set(chain[:j])
                    sum_axes = tuple(i for i, p in enumerate(pa) if p not in kept)
                    coarse = counts.sum(axis=sum_axes, keepdims=True)
                    prior = (coarse + alpha * prior) / (coarse.sum(axis=-1, keepdims=True) + alpha)
            totals = counts.sum(axis=-1, keepdims=True)
            self.cpts[node] = (counts + alpha * prior) / (totals + alpha)
        return self

    def card(self, node: str) -> int:
        return len(self.states[node])

    def require_fitted(self) -> None:
        if set(self.cpts) != set(self.order):
            raise RuntimeError("network has no CPTs yet; call .fit(df) first")

    def mean_log_likelihood(self, df: pd.DataFrame) -> float:
        """Average log P(row) of the rows in ``df`` under the network."""
        self.require_fitted()
        codes = self.encode(df)
        total = np.zeros(len(df))
        for node in self.order:
            idx = tuple(codes[p] for p in self.parents[node]) + (codes[node],)
            total += np.log(self.cpts[node][idx])
        return float(total.mean())

    # ----------------------------------------------------------- intervention
    def intervene(self, do: dict[str, str]) -> "BayesNet":
        """Graph surgery for ``do(node = state)``: cut the node's incoming edges
        and pin it to the given state. Different from conditioning on it."""
        self.require_fitted()
        new_parents = {n: ([] if n in do else list(ps)) for n, ps in self.parents.items()}
        new = BayesNet(self.states, new_parents)
        for node, cpt in self.cpts.items():
            if node in do:
                pinned = np.zeros(self.card(node))
                pinned[self.states[node].index(do[node])] = 1.0
                new.cpts[node] = pinned
            else:
                new.cpts[node] = cpt.copy()
        return new
