"""Parse explicit query dates without consulting answers, gold, or key_time.

This module extracts constraints. It does not infer fact validity from dates in
passages. Unknown/ambiguous expressions stay unavailable rather than being guessed.
"""

from __future__ import annotations

import calendar
import re
from dataclasses import asdict, dataclass
from datetime import date

from .data import SelectionQuery, canonical_relation


PARSER_VERSION = "explicit-query-dates-v1"
SUPPORTED_RELATIONS = frozenset({"before", "after", "between", "as of", "by", "until",
                                 "from", "since", "in", "on"})
MONTHS = {name.lower(): i for i, name in enumerate(calendar.month_name) if name}
MONTHS.update({name.lower(): i for i, name in enumerate(calendar.month_abbr) if name})
MONTHS["sept"] = 9


@dataclass(frozen=True)
class DateSpan:
    start: date
    end: date
    precision: str
    raw: str

    def as_dict(self) -> dict:
        return {"start": self.start.isoformat(), "end": self.end.isoformat(),
                "precision": self.precision, "raw": self.raw}


@dataclass(frozen=True)
class QueryConstraint:
    relation: str
    status: str
    raw_expression: str
    anchors: tuple[DateSpan, ...] = ()
    ordinal_intent: str | None = None
    parser_version: str = PARSER_VERSION

    @property
    def available(self) -> bool:
        return self.status == "available"

    def as_dict(self) -> dict:
        result = asdict(self)
        result["anchors"] = [anchor.as_dict() for anchor in self.anchors]
        result["available"] = self.available
        return result


def parse_date_expression(expression: str) -> DateSpan | None:
    text = expression.strip().strip("?.! ")
    normalized = re.sub(r"\s+", " ", text.replace(",", " ")).strip()
    normalized = re.sub(r"\b(\d{1,2})(?:st|nd|rd|th)\b", r"\1", normalized, flags=re.I)
    match = re.fullmatch(r"(\d{4})", normalized)
    if match:
        year = int(match[1])
        if 1 <= year <= 9999:
            return DateSpan(date(year, 1, 1), date(year, 12, 31), "year", text)
        return None
    match = re.fullmatch(r"(\d{3}[0])s", normalized)
    if match:
        year = int(match[1])
        # '1900s' can refer to a century or a decade; do not silently choose.
        if year % 100 and 1 <= year <= 9990:
            return DateSpan(date(year, 1, 1), date(year + 9, 12, 31), "decade", text)
        return None
    match = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", normalized)
    if match:
        try:
            point = date(*map(int, match.groups()))
        except ValueError:
            return None
        return DateSpan(point, point, "day", text)
    patterns = (
        (r"([A-Za-z]+)\.? (\d{1,2}) (\d{4})", "mdy"),
        (r"(\d{1,2}) ([A-Za-z]+)\.? (\d{4})", "dmy"),
        (r"([A-Za-z]+)\.? (\d{4})", "my"),
    )
    for pattern, order in patterns:
        match = re.fullmatch(pattern, normalized)
        if not match:
            continue
        parts = match.groups()
        month_name = parts[1] if order == "dmy" else parts[0]
        month = MONTHS.get(month_name.lower())
        if month is None:
            return None
        year = int(parts[-1])
        try:
            if order == "my":
                return DateSpan(date(year, month, 1),
                                date(year, month, calendar.monthrange(year, month)[1]),
                                "month", text)
            day = int(parts[0] if order == "dmy" else parts[1])
            point = date(year, month, day)
        except (ValueError, calendar.IllegalMonthError):
            return None
        return DateSpan(point, point, "day", text)
    return None


def parse_range(expression: str) -> tuple[DateSpan, DateSpan] | None:
    # Full endpoints are required. Shared-year expressions are left for v2.
    for separator in (r"\s+and\s+", r"\s+to\s+", r"\s+until\s+",
                      r"\s*[–—]\s*", r"\s+-\s+", r"(?<=\d{4})-(?=\d{4})"):
        parts = re.split(separator, expression, flags=re.I)
        if len(parts) != 2:
            continue
        left, right = (parse_date_expression(part) for part in parts)
        if left and right and left.start <= right.end:
            return left, right
    return None


def parse_query_constraint(query: SelectionQuery) -> QueryConstraint:
    relation = canonical_relation(query.time_relation)
    if not relation:
        return QueryConstraint("", "missing_relation", "")
    display_relation = relation.replace(" ", "_")
    if relation not in SUPPORTED_RELATIONS:
        return QueryConstraint(display_relation, "unsupported_relation", "")
    pattern = r"\b" + r"\s+".join(map(re.escape, relation.split())) + r"\b"
    matches = list(re.finditer(pattern, query.question, re.I))
    if not matches:
        return QueryConstraint(display_relation, "relation_not_in_question", "")
    # A 'by'/'in' elsewhere in the question may be unrelated to time.
    expression = query.question[matches[-1].end():].strip().rstrip("?.! ")
    prefix = query.question[:matches[-1].start()]
    first = bool(re.search(r"\b(first|earliest)\b", prefix, re.I))
    last = bool(re.search(r"\b(last|latest|most recent)\b", prefix, re.I))
    intent = "mixed" if first and last else "first" if first else "last" if last else None
    result = lambda status, anchors=(): QueryConstraint(
        display_relation, status, expression, anchors, intent)
    if relation in {"between", "from"}:
        interval = parse_range(expression)
        if interval:
            return result("available", interval)
        if relation == "between":
            return result("unparseable_range")
    point = parse_date_expression(expression)
    if point:
        return result("available", (point,))
    return result("unparseable_date")
