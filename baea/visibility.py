"""Reader-visible text and independent R/CT/ICS feature-view switches.

The selector accepts prepared features, never answers or gold evidence.
Semantic arrays must already be min-max normalized within each view's pool.
"""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Condition:
    name: str
    R: str = "F"
    C: str = "F"
    I: str = "F"
    direct_CT: bool = True
    relevance_only: bool = False


CONDITIONS = tuple(Condition(r + c + i, r, c, i)
                   for r in "FV" for c in "FV" for i in "FV") + (
    Condition("noCT_F", direct_CT=False),
    Condition("noCT_V", "V", "V", "V", False),
    Condition("relevance_F", relevance_only=True),
    Condition("relevance_V", "V", "V", "V", relevance_only=True),
)
BY_NAME = {condition.name: condition for condition in CONDITIONS}


def capped(tokenizer, text, limit):
    if type(limit) is not int or limit < 1:
        raise ValueError("Positive token cap required")
    tokens = tokenizer.encode(text, add_special_tokens=False)
    visible = text if len(tokens) <= limit else tokenizer.decode(tokens[:limit], skip_special_tokens=True)
    return visible, len(tokens), min(len(tokens), limit)


def visible_text(tokenizer, title, text, title_cap=32, body_cap=256):
    title, title_tokens, title_visible = capped(tokenizer, title, title_cap)
    text, body_tokens, body_visible = capped(tokenizer, text, body_cap)
    return dict(title=title, text=text, title_tokens=title_tokens, body_tokens=body_tokens,
                visible_title_tokens=title_visible, visible_body_tokens=body_visible,
                title_truncated=title_tokens > title_cap, body_truncated=body_tokens > body_cap)


def select_features(query, candidates, semantic, condition, k=20):
    """Select using independent full (F) or reader-visible (V) components."""
    if any(view not in ("F", "V") for view in (condition.R, condition.C, condition.I)):
        raise ValueError("Unknown feature view")
    if type(k) is not int or not 0 < k <= len(candidates):
        raise ValueError("Invalid passage budget")
    if len({row["passage_id"] for row in candidates}) != len(candidates):
        raise ValueError("Candidate IDs must be distinct")
    names = frozenset(query["facet_names"])
    count = len(names)
    relevance = semantic["R" + condition.R]
    if len(relevance) != len(candidates) or any(
            not math.isfinite(value) or not 0 <= value <= 1 for value in relevance):
        raise ValueError("Invalid normalized relevance")
    dates = [row["CT_" + condition.C] for row in candidates]
    covers = [frozenset(row["ICS_" + condition.I]) for row in candidates]
    if any(not cover <= names for cover in covers):
        raise ValueError("Candidate covers unavailable query categories")
    remaining, covered, trace = set(range(len(candidates))), frozenset(), []
    for _ in range(k):
        values = {}
        for index in remaining:
            temporal = dates[index]["value"]
            gain = len(covers[index] - covered) / count if count else None
            if temporal is not None and (not math.isfinite(temporal) or not 0 <= temporal <= 1):
                raise ValueError("Invalid CT")
            active = condition.direct_CT and not condition.relevance_only and temporal is not None
            denominator = 1.0 if condition.relevance_only else 0.5 + 0.3 * active + 0.2 * (count > 0)
            utility = relevance[index] if condition.relevance_only else (
                0.5 * relevance[index] + (0.3 * temporal if active else 0.0)
                + (0.2 * gain if count else 0.0)) / denominator
            values[index] = utility, gain, denominator, active
        best = min(remaining, key=lambda index: (
            -values[index][0], -relevance[index], candidates[index]["input_rank"],
            candidates[index]["passage_id"]))
        row = candidates[best]
        utility, gain, denominator, active = values[best]
        trace.append(dict(passage_id=row["passage_id"], input_rank=row["input_rank"],
                          relevance=relevance[best], temporal=dates[best]["value"],
                          temporal_status=dates[best]["status"], coverage=gain, utility=utility,
                          newly_covered=sorted(covers[best] - covered), covered_before=sorted(covered),
                          category_membership=sorted(covers[best]), coverage_denominator=count,
                          denominator=denominator, CT_scoring_available=active,
                          effective_R=1.0 if condition.relevance_only else 0.5 / denominator,
                          effective_C=0.3 / denominator if active else 0.0,
                          effective_ICS=0.2 / denominator if count and not condition.relevance_only else 0.0))
        covered |= covers[best]
        remaining.remove(best)
    return trace
