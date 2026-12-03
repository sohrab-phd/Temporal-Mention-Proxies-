"""Shared-pool evidence allocation with deterministic traces and no labels."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

from .data import SelectionQuery
from .pools import Candidate
from .signals import covered_facets, incremental_coverage, query_facets, temporal_signal

ALLOCATION_VERSION = 'shared-pool-greedy-v1'
WEIGHTS = {'relevance': .5, 'temporal': .3, 'coverage': .2}
METHODS = ('bm25', 'relevance', 'freshness', 'hybrid', 'mmr', 'baea_fixed',
           'baea_no_temporal', 'baea_no_coverage')


def minmax(values: Sequence[float]) -> tuple[float, ...]:
    if not values or any(not math.isfinite(value) for value in values):
        raise ValueError('Normalization requires nonempty finite scores')
    low, high = min(values), max(values)
    return tuple((value - low) / (high - low) if high > low else .5 for value in values)


def available_utility(scores: Mapping[str, float | None], weights: Mapping[str, float]) -> float:
    if any(not math.isfinite(weight) or weight < 0 for weight in weights.values()):
        raise ValueError('Weights must be finite and nonnegative')
    numerator = denominator = 0.
    for name, weight in weights.items():
        value = scores.get(name)
        if value is None or not weight:
            continue
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError('Available component scores must be finite in [0,1]')
        numerator += weight * value
        denominator += weight
    if denominator <= 0:
        raise ValueError('No positive-weight available component')
    return numerator / denominator


@dataclass(frozen=True)
class SelectionStep:
    passage_id: str
    input_rank: int
    relevance: float
    temporal: float | None
    temporal_status: str
    coverage: float | None
    freshness: float | None
    utility: float
    newly_covered: tuple[str, ...]


def select(query: SelectionQuery, candidates: Sequence[Candidate], relevance_scores: Sequence[float],
           k: int, method: str, *, passage_vectors=None, mmr_lambda: float = .7) -> tuple[SelectionStep, ...]:
    if method not in METHODS:
        raise ValueError('Unknown method: ' + method)
    if type(k) is not int or not 0 < k <= len(candidates):
        raise ValueError('Budget must be positive and within the actual candidate pool')
    if len(relevance_scores) != len(candidates) or len({c.passage_id for c in candidates}) != len(candidates):
        raise ValueError('Scores and distinct candidates must align')
    relevance = minmax(relevance_scores)
    facets = query_facets(query)
    dates = [temporal_signal(query, candidate.text) for candidate in candidates]
    cover = [covered_facets(facets, candidate.title, candidate.text, signal)
             for candidate, signal in zip(candidates, dates)]
    newest = [max((mention.span.end.toordinal() for mention in signal.mentions), default=None) for signal in dates]
    known_newest = [value for value in newest if value is not None]
    low, high = (min(known_newest), max(known_newest)) if known_newest else (0, 0)
    freshness = [None if value is None else (value-low)/(high-low) if high>low else .5 for value in newest]
    similarities = None
    if method == 'mmr':
        import numpy as np
        vectors = np.asarray(passage_vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(candidates) or not np.isfinite(vectors).all():
            raise ValueError('MMR requires aligned finite passage vectors')
        norms = np.linalg.norm(vectors, axis=1)
        if (norms <= 0).any() or not 0 <= mmr_lambda <= 1:
            raise ValueError('Invalid MMR vectors or lambda')
        vectors = vectors / norms[:, None]
        similarities = np.clip(vectors @ vectors.T, 0, 1)
    remaining = set(range(len(candidates)))
    selected, trace, covered = [], [], frozenset()
    for _ in range(k):
        utilities, coverage = {}, {}
        for i in remaining:
            coverage[i] = incremental_coverage(facets, cover[i], covered)
            if method == 'bm25':
                utilities[i] = candidates[i].score
            elif method == 'relevance':
                utilities[i] = relevance[i]
            elif method == 'freshness':
                # Date-bearing candidates rank first; undated ties use relevance.
                utilities[i] = freshness[i] if freshness[i] is not None else -1.
            elif method == 'hybrid':
                utilities[i] = available_utility({'relevance': relevance[i], 'freshness': freshness[i]},
                                                  {'relevance': .5, 'freshness': .5})
            elif method == 'mmr':
                redundancy = max((float(similarities[i, j]) for j in selected), default=0.)
                utilities[i] = mmr_lambda * relevance[i] - (1 - mmr_lambda) * redundancy
            else:
                weights = dict(WEIGHTS)
                if method == 'baea_no_temporal':
                    weights['temporal'] = 0.
                if method == 'baea_no_coverage':
                    weights['coverage'] = 0.
                utilities[i] = available_utility({'relevance': relevance[i], 'temporal': dates[i].score,
                                                   'coverage': coverage[i]}, weights)
        best = min(remaining, key=lambda i: (-utilities[i], -relevance[i], candidates[i].rank, candidates[i].passage_id))
        trace.append(SelectionStep(candidates[best].passage_id, candidates[best].rank, relevance[best],
                                   dates[best].score, dates[best].status, coverage[best], freshness[best],
                                   utilities[best], tuple(sorted(cover[best] - covered))))
        selected.append(best)
        covered |= cover[best]
        remaining.remove(best)
    return tuple(trace)
