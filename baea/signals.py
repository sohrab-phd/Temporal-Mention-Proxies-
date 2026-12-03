"""Label-free lexical facets and explicit-date compatibility proxies.

Dates in a passage do not establish the validity of the passage's claims. The
outputs here are selection signals only, never independent TV/TN annotations.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import re
import unicodedata

from .data import SelectionQuery
from .temporal import DateSpan, QueryConstraint, parse_date_expression, parse_query_constraint

SIGNAL_VERSION = 'explicit-dates-lexical-facets-v1'
MONTH_PATTERN = r'(?:January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.?'
DATE_PATTERN = re.compile(
    rf'(?<!\w)(?:\d{{4}}-\d{{2}}-\d{{2}}|{MONTH_PATTERN}\s+\d{{1,2}}(?:st|nd|rd|th)?[,]?\s+\d{{4}}|'
    rf'\d{{1,2}}(?:st|nd|rd|th)?\s+{MONTH_PATTERN}\s+\d{{4}}|{MONTH_PATTERN}\s+\d{{4}}|\d{{4}}s|\d{{4}})(?!\w)', re.I)
STOP_WORDS = frozenset('a an the of to for at by with from in on and or as before after between since until '
                      'who whom whose what which where when why how is are was were be been being do does did '
                      'has have had will would can could should that this these those it its he she they their '
                      'we you i me his her them first earliest last latest most recent'.split())


@dataclass(frozen=True)
class Mention:
    span: DateSpan
    offset_start: int
    offset_end: int


@dataclass(frozen=True)
class DateSignal:
    score: float | None
    status: str
    compatible: int = 0
    conflicting: int = 0
    uncertain: int = 0
    mentions: tuple[Mention, ...] = ()


def extract_dates(text: str) -> tuple[Mention, ...]:
    """Longest recognized formats consume their year; malformed formats don't.

    Only four-digit AD years >=1000 are accepted in free prose. No implicit
    'present', snapshot date, publication date, BCE, or shared-year reconstruction.
    """
    mentions = []
    for match in DATE_PATTERN.finditer(text):
        # BCE years and malformed ISO dates must not turn into plausible AD years.
        if re.match(r'\s*(?:BC|BCE)\b', text[match.end():], re.I):
            continue
        span = parse_date_expression(match[0])
        if span is not None and span.start.year >= 1000:
            mentions.append(Mention(span, match.start(), match.end()))
    return tuple(mentions)


def _units(text: str, mentions: tuple[Mention, ...]) -> tuple[DateSpan, ...]:
    """Join adjacent full dates only for explicit range separators."""
    units, i = [], 0
    while i < len(mentions):
        left = mentions[i]
        if i + 1 < len(mentions):
            right = mentions[i + 1]
            bridge = text[left.offset_end:right.offset_start]
            prefix = text[max(0, left.offset_start - 12):left.offset_start]
            range_bridge = bool(re.fullmatch(r'\s*(?:[-–—]|to|until|through)\s*', bridge, re.I))
            between = bool(re.search(r'\bbetween\s*$', prefix, re.I)) and bool(re.fullmatch(r'\s+and\s+', bridge, re.I))
            if (range_bridge or between) and left.span.start <= right.span.end:
                units.append(DateSpan(left.span.start, right.span.end, 'explicit_interval',
                                      text[left.offset_start:right.offset_end]))
                i += 2
                continue
        units.append(left.span)
        i += 1
    return tuple(units)


def _compatible(constraint: QueryConstraint, span: DateSpan) -> bool | None:
    anchors, relation = constraint.anchors, constraint.relation
    left, right = anchors[0].start, anchors[-1].end
    if relation == 'before':
        return True if span.end < left else False if span.start >= left else None
    if relation == 'after':
        return True if span.start > right else False if span.end <= right else None
    if relation in {'by', 'until'}:
        return True if span.end <= right else False if span.start > right else None
    if relation in {'since', 'from'} and len(anchors) == 1:
        return True if span.start >= left else False if span.end < left else None
    if relation == 'as_of':
        # A prior event date alone says nothing about whether a state persists.
        if span.precision != 'explicit_interval' and span.end < left:
            return None
    # between/from-range/in/on/as_of: interval overlap is a mention-level proxy.
    return span.start <= right and span.end >= left


def temporal_signal(query: SelectionQuery, passage_text: str) -> DateSignal:
    constraint = parse_query_constraint(query)
    mentions = extract_dates(passage_text)
    if not constraint.available:
        return DateSignal(None, 'query_' + constraint.status, mentions=mentions)
    if not mentions:
        return DateSignal(None, 'no_explicit_passage_dates')
    outcomes = [_compatible(constraint, span) for span in _units(passage_text, mentions)]
    compatible = sum(value is True for value in outcomes)
    conflicting = sum(value is False for value in outcomes)
    uncertain = sum(value is None for value in outcomes)
    known = compatible + conflicting
    score = compatible / known if known else None
    return DateSignal(score, 'mention_proxy_available' if known else 'all_mentions_uncertain',
                      compatible, conflicting, uncertain, mentions)


def word_tokens(text: str) -> tuple[str, ...]:
    normalized = unicodedata.normalize('NFKC', text).casefold()
    return tuple(re.findall(r'[^\W\d_]+', normalized, re.UNICODE))


def lexical_stems(text: str) -> frozenset[str]:
    # Porter needs no downloaded NLTK resources; record NLTK version at runtime.
    from nltk.stem import PorterStemmer
    stemmer = PorterStemmer()
    return frozenset(stemmer.stem(word) for word in word_tokens(text) if word not in STOP_WORDS)


@dataclass(frozen=True)
class Facets:
    entity: frozenset[str]
    relation: frozenset[str]
    temporal_available: bool

    @property
    def names(self) -> frozenset[str]:
        return frozenset(name for name, available in
                         (('entity', bool(self.entity)), ('relation', bool(self.relation)),
                          ('temporal', self.temporal_available)) if available)


def query_facets(query: SelectionQuery) -> Facets:
    constraint = parse_query_constraint(query)
    content = query.question
    if constraint.raw_expression:
        # The relation preceding the parser's trailing expression is omitted too.
        pattern = r'\b' + r'\s+'.join(map(re.escape, query.time_relation.split())) + r'\b'
        matches = list(re.finditer(pattern, content, re.I))
        if matches:
            content = content[:matches[-1].start()]
    # Proper-case words are a lexical entity proxy, not a named-entity model.
    proper = re.findall(r'\b[A-Z][\w]*(?:[\u2019\x27][\w]+)?\b', content)
    entity = lexical_stems(' '.join(proper))
    relation = lexical_stems(content) - entity
    return Facets(entity, relation, constraint.available)


def covered_facets(facets: Facets, title: str, text: str, temporal: DateSignal) -> frozenset[str]:
    tokens = lexical_stems(title + ' ' + text)
    covered = set()
    if facets.entity and facets.entity <= tokens:
        covered.add('entity')
    if facets.relation and facets.relation <= tokens:
        covered.add('relation')
    if facets.temporal_available and temporal.score is not None and temporal.score > 0:
        covered.add('temporal')
    return frozenset(covered)


def incremental_coverage(facets: Facets, covered: frozenset[str],
                         already_covered: frozenset[str]) -> float | None:
    return len((covered & facets.names) - already_covered) / len(facets.names) if facets.names else None
