"""Keep selection inputs separate from benchmark labels and diagnostic metadata."""

from __future__ import annotations

import csv
import hashlib
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path


def clean_text(value: str | None) -> str:
    return " ".join((value or "").replace("\\n", "\n").split())


def canonical_relation(value: str | None) -> str:
    return clean_text(value).lower().replace("_", " ")


@dataclass(frozen=True)
class SelectionQuery:
    query_id: str
    question: str
    time_relation: str


@dataclass(frozen=True)
class EvaluationLabels:
    answers: tuple[str, ...]
    gold_evidence: tuple[str, ...]


@dataclass(frozen=True)
class DiagnosticMetadata:
    original_dataset: str
    original_id: str
    original_question: str
    key_time: str
    exact_time: str
    group_id: str


@dataclass(frozen=True)
class Example:
    selection: SelectionQuery
    labels: EvaluationLabels
    metadata: DiagnosticMetadata

    @property
    def in_standard_view(self) -> bool:
        # Parser success must not change the published benchmark denominator.
        return bool(self.selection.time_relation)


def question_group(source: str, original_question: str) -> str:
    text = unicodedata.normalize("NFKC", clean_text(original_question)).casefold()
    payload = clean_text(source).lower() + "\0" + text
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_examples(path: str | Path) -> list[Example]:
    required = {
        "id", "question", "answer", "time_relation", "original_dataset",
        "original_question", "gold_evidence_1", "gold_evidence_2",
    }
    examples: list[Example] = []
    seen: set[str] = set()
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing CSV columns: {sorted(missing)}")
        for line_number, row in enumerate(reader, 2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Malformed CSV record near line {line_number}")
            query_id, question = clean_text(row["id"]), clean_text(row["question"])
            answer = row["answer"].strip()
            source = clean_text(row["original_dataset"]).lower()
            original_question = clean_text(row["original_question"])
            if not all((query_id, question, answer, source, original_question)):
                raise ValueError(f"Empty required value near line {line_number}")
            if query_id in seen:
                raise ValueError(f"Duplicate query ID: {query_id}")
            seen.add(query_id)
            # CSV answers are single strings. Never split names on commas.
            gold = tuple(dict.fromkeys(
                row[name].strip() for name in ("gold_evidence_1", "gold_evidence_2")
                if row[name].strip()
            ))
            if not gold:
                raise ValueError(f"No gold evidence for {query_id}")
            examples.append(Example(
                selection=SelectionQuery(query_id, question, canonical_relation(row["time_relation"])),
                labels=EvaluationLabels((answer,), gold),
                metadata=DiagnosticMetadata(
                    source, row.get("original_id", "").strip(), original_question,
                    row.get("key_time", "").strip(), row.get("exact_time", "").strip(),
                    question_group(source, original_question),
                ),
            ))
    if not examples:
        raise ValueError("The dataset is empty")
    return examples


def dataset_view(examples: list[Example], mode: str) -> list[Example]:
    if mode == "standard":
        return [example for example in examples if example.in_standard_view]
    if mode == "full":
        return list(examples)
    raise ValueError(f"Unknown dataset view: {mode}")


def scientific_notation_ids(examples: list[Example]) -> list[str]:
    pattern = re.compile(r"[+-]?\d+(?:\.\d+)?[eE][+-]?\d+")
    return [example.selection.query_id for example in examples
            if pattern.fullmatch(example.metadata.original_id)]
