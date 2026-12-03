"""MRAG temporal-coefficient adaptation on whole passages in a shared pool.

This intentionally omits MRAG question-focused LLM summaries, sentence retrieval,
and its semantic ranker. It must be reported as MRAG coefficient adaptation,
never a full reproduction or a score comparable to the published MRAG pipeline.
"""
from __future__ import annotations

import re
from typing import Sequence

from .allocation import minmax, SelectionStep
from .data import SelectionQuery
from .pools import Candidate
from .signals import temporal_signal
from .temporal import parse_query_constraint

ADAPTER_VERSION = 'mrag-coefficient-shared-passages-v1'
UPSTREAM_REVISION = '19f3bcf9a365f9379e12edc13bec96c9ec557e1a'


def coefficient(query: SelectionQuery, text: str) -> float:
    constraint = parse_query_constraint(query)
    if not constraint.available:
        return .5
    relation = constraint.relation.replace('_', ' ')
    years = [anchor.start.year for anchor in constraint.anchors]
    # Match upstream's inclusive year tests, including its as_of->before mapping.
    if len(years) == 2:
        start, end = min(years), max(years)
        predicate = lambda year: start <= year <= end
    elif relation in {'before', 'as of', 'by', 'until'}:
        end, start = years[0], years[0] - 50
        predicate = lambda year: year <= years[0]
    elif relation in {'after', 'from', 'since'}:
        start, end = years[0], years[0] + 50
        predicate = lambda year: year >= years[0]
    else:
        return .5
    # The upstream helper accepts four-digit years; preserve a year-level signal.
    passage_years = [int(value) for value in re.findall(r'\b[12]\d{3}\b', text)]
    relevant = [year for year in passage_years if predicate(year)]
    if not relevant or start == end:
        return .5
    first = constraint.ordinal_intent == 'first'
    closest = min(relevant) if first else max(relevant)
    if not start <= closest <= end:
        return .5  # Upstream interp1d exception fallback.
    fraction = (closest - start) / (end - start)
    return 1 - .4 * fraction if first else .6 + .4 * fraction


def select_mrag_adapter(query: SelectionQuery, candidates: Sequence[Candidate],
                        relevance_scores: Sequence[float], k: int) -> tuple[SelectionStep, ...]:
    if type(k) is not int or not 0 < k <= len(candidates) or len(candidates) != len(relevance_scores):
        raise ValueError('Invalid budget or score alignment')
    if len({candidate.passage_id for candidate in candidates}) != len(candidates):
        raise ValueError('Duplicate candidate IDs')
    relevance = minmax(relevance_scores)
    coefficients = [coefficient(query, candidate.text) for candidate in candidates]
    utility = [r * c for r, c in zip(relevance, coefficients)]
    order = sorted(range(len(candidates)), key=lambda i: (-utility[i], -relevance[i], candidates[i].rank, candidates[i].passage_id))[:k]
    return tuple(SelectionStep(candidates[i].passage_id, candidates[i].rank, relevance[i], coefficients[i],
                               'mrag_year_coefficient_proxy', None, None, utility[i], ()) for i in order)
