"""Factorial CT, temporal-category and normalization interventions.

Extracted from revision02_core.py; historical filesystem gates are omitted.
CT absence and a measured zero remain distinct. Removing direct CT does not
remove the temporal category from incremental coverage unless requested.
"""

from dataclasses import dataclass
import hashlib
import math

from .allocation import minmax
from .signals import covered_facets, query_facets, temporal_signal


@dataclass(frozen=True)
class Variant:
    name: str
    explicit: bool = True
    temporal_category: bool = True
    normalization: str = "available"
    score_policy: str = "real"
    lexical_rescale: bool = False
    relevance_only: bool = False


VARIANTS = tuple(
    Variant(f"C{c}_T{t}_{normalization}", bool(c), bool(t), normalization)
    for c in (0, 1)
    for t in (0, 1)
    for normalization in ("available", "fixed")
) + (
    Variant("mean_T1_available", score_policy="mean"),
    Variant("mean_T1_fixed", normalization="fixed", score_policy="mean"),
    Variant("neutral_T1_fixed", normalization="fixed", score_policy="neutral"),
    Variant("zero_fill_T1_available", score_policy="zero_fill"),
    Variant("C0_Lrescaled_fixed", False, False, "fixed", lexical_rescale=True),
    Variant("C1_Lrescaled_fixed", True, False, "fixed", lexical_rescale=True),
    Variant("relevance", relevance_only=True),
)
BY_NAME = {variant.name: variant for variant in VARIANTS}


def temporal_control(values, query_id, *, policy="real", seed=None):
    """Constant/permuted CT controls preserve the original missingness mask.

    The returned values affect direct CT scoring only. Category membership must
    still be constructed from the original dates by prepare_features().
    """
    result = list(values)
    known = [index for index, value in enumerate(values) if value is not None]
    if any(not math.isfinite(values[index]) or not 0 <= values[index] <= 1 for index in known):
        raise ValueError("Invalid CT values")
    if policy == "real":
        return result
    if policy == "mean":
        replacement = [sum(values[index] for index in known) / len(known)] * len(known) if known else []
    elif policy == "permuted":
        import numpy as np
        if type(seed) is not int:
            raise ValueError("An explicit integer seed is required")
        per_query = int(hashlib.sha256((str(seed) + "|" + query_id).encode()).hexdigest()[:16], 16)
        replacement = np.random.default_rng(per_query).permutation([values[index] for index in known])
    else:
        raise ValueError("Unknown CT control")
    for index, value in zip(known, replacement):
        result[index] = float(value)
    return result


def components(r, c, coverage, variant, known_mean=0.5):
    """Return utility and the effective component coefficients."""
    if variant.normalization not in ("available", "fixed"):
        raise ValueError("Unknown normalization")
    for value in (r, c, coverage, known_mean):
        if value is not None and (not math.isfinite(value) or not 0 <= value <= 1):
            raise ValueError("Components must be finite in [0, 1]")
    if r is None:
        raise ValueError("Relevance is always available")
    observed = c is not None
    if variant.score_policy == "mean":
        used = known_mean if observed else None
    elif variant.score_policy == "neutral":
        used = c if observed else 0.5
    elif variant.score_policy == "zero_fill":
        used = c if observed else 0.0
    elif variant.score_policy == "real":
        used = c
    else:
        raise ValueError("Unknown CT intervention")
    if variant.relevance_only:
        return dict(utility=r, denominator=1.0, effective_R=1.0, effective_C=0.0,
                    effective_ICS=0.0, observed_A=observed, scoring_A=False, utility_C=None)
    scoring = variant.explicit and used is not None
    denominator = (1.0 if variant.normalization == "fixed" else
                   0.5 + 0.3 * scoring + 0.2 * (coverage is not None))
    numerator = 0.5 * r + (0.3 * used if scoring else 0.0)
    numerator += 0.2 * coverage if coverage is not None else 0.0
    return dict(utility=numerator / denominator, denominator=denominator,
                effective_R=0.5 / denominator, effective_C=0.3 / denominator if scoring else 0.0,
                effective_ICS=0.2 / denominator if coverage is not None else 0.0,
                observed_A=observed, scoring_A=scoring, utility_C=used if variant.explicit else None)


def prepare_features(query, candidates, raw_scores):
    """Compute label-free features once for all factorial conditions."""
    if len(candidates) != len(raw_scores):
        raise ValueError("Scores and candidates must align")
    facets = query_facets(query)
    dates = [temporal_signal(query, candidate.text) for candidate in candidates]
    covers = [covered_facets(facets, candidate.title, candidate.text, signal)
              for candidate, signal in zip(candidates, dates)]
    newest = [max((m.span.end.toordinal() for m in signal.mentions), default=None)
              for signal in dates]
    known = [value for value in newest if value is not None]
    low, high = (min(known), max(known)) if known else (0, 0)
    freshness = [None if value is None else (value - low) / (high - low) if high > low else 0.5
                 for value in newest]
    return dict(facets=facets, dates=dates, covers=covers, freshness=freshness,
                relevance=minmax(raw_scores))


def select_features(candidates, features, k, variant):
    """Greedy factorial selector, preserving the original category denominator."""
    if type(k) is not int or not 0 < k <= len(candidates):
        raise ValueError("Invalid passage budget")
    if len({candidate.passage_id for candidate in candidates}) != len(candidates):
        raise ValueError("Candidate IDs must be distinct")
    if any(len(features[key]) != len(candidates)
           for key in ("dates", "covers", "freshness", "relevance")):
        raise ValueError("Feature arrays must align with candidates")
    full_names = features["facets"].names
    active = full_names if variant.temporal_category else full_names - {"temporal"}
    denominator = len(active) if variant.lexical_rescale else len(full_names)
    known = [signal.score for signal in features["dates"] if signal.score is not None]
    mean = sum(known) / len(known) if known else 0.5
    remaining, covered, trace = set(range(len(candidates))), frozenset(), []
    for _ in range(k):
        scores = {}
        for index in remaining:
            newly = (features["covers"][index] & active) - covered
            coverage = len(newly) / denominator if denominator else None
            values = components(features["relevance"][index], features["dates"][index].score,
                                coverage, variant, mean)
            scores[index] = values | {"coverage": coverage, "newly_covered": sorted(newly)}
        best = min(remaining, key=lambda index: (
            -scores[index]["utility"], -features["relevance"][index],
            candidates[index].rank, candidates[index].passage_id))
        candidate, signal = candidates[best], features["dates"][best]
        newly = set(scores[best]["newly_covered"])
        trace.append(dict(passage_id=candidate.passage_id, input_rank=candidate.rank,
                          relevance=features["relevance"][best], temporal=signal.score,
                          temporal_status=signal.status, freshness=features["freshness"][best],
                          coverage_denominator=denominator, active_categories=sorted(active),
                          newly_lexical=len(newly - {"temporal"}), newly_temporal=int("temporal" in newly),
                          covered_before=sorted(covered), **scores[best]))
        covered |= features["covers"][best] & active
        remaining.remove(best)
    return trace
