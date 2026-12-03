"""One portable selection entry point using externally prepared relevance scores.

No model is loaded by this command. BGE and reader inference remain explicit
library operations. Inputs contain queries and candidates, never answer labels.
"""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import traceback

from .allocation import METHODS, select
from .data import SelectionQuery
from .interventions import BY_NAME, prepare_features, select_features
from .mrag_adapter import select_mrag_adapter
from .pools import Candidate
from .retrieval import hash_json


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")


def parse_record(record):
    if set(record) != {"query", "candidates", "relevance_scores"}:
        raise ValueError("Only query, candidates and relevance_scores are accepted; labels are forbidden")
    query = SelectionQuery(**record["query"])
    if not all(isinstance(value, str) for value in asdict(query).values()):
        raise ValueError("Query fields must be strings")
    if not query.query_id.strip() or not query.question.strip():
        raise ValueError("Query ID and question are required")
    candidates = tuple(Candidate(**value) for value in record["candidates"])
    scores = record["relevance_scores"]
    if not candidates or len(scores) != len(candidates):
        raise ValueError("A nonempty candidate pool and aligned relevance scores are required")
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in scores):
        raise ValueError("Relevance scores must be finite numbers")
    if len({candidate.passage_id for candidate in candidates}) != len(candidates):
        raise ValueError("Candidate IDs must be distinct")
    for rank, candidate in enumerate(candidates, 1):
        if not all(isinstance(getattr(candidate, key), str)
                   for key in ("passage_id", "title", "text", "section", "content_sha256")):
            raise ValueError("Candidate text and identifiers must be strings")
        if not candidate.passage_id.strip() or not candidate.text.strip():
            raise ValueError("Candidate ID and body must be nonempty")
        if type(candidate.rank) is not int or candidate.rank != rank:
            raise ValueError("Candidate ranks must follow input order starting at one")
        if type(candidate.source_rowid) is not int or candidate.source_rowid < 1:
            raise ValueError("Positive integer source row IDs required")
        if type(candidate.score) not in (int, float) or not math.isfinite(candidate.score):
            raise ValueError("Finite retrieval scores required")
        payload = dict(id=candidate.passage_id, title=candidate.title,
                       text=candidate.text, section=candidate.section)
        if candidate.content_sha256 != hash_json(payload):
            raise ValueError("Candidate content hash differs")
    return query, candidates, scores


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Label-free query/pool/score JSONL")
    parser.add_argument("--output", type=Path, required=True, help="New output directory outside this release")
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--method", choices=tuple(name for name in METHODS if name != "mmr") + ("mrag_adapter",))
    choice.add_argument("--variant", choices=tuple(BY_NAME))
    parser.add_argument("--budgets", nargs="+", type=int, default=[1, 3, 5, 10, 20])
    args = parser.parse_args(argv)
    source, output = args.input.resolve(strict=True), args.output.resolve()
    package = Path(__file__).resolve().parents[1]
    if output == package or package in output.parents:
        parser.error("Outputs must be outside the release; published artifacts are immutable")
    if output == source or output in source.parents:
        parser.error("Output must not contain the input file")
    if not args.budgets or min(args.budgets) < 1 or len(set(args.budgets)) != len(args.budgets):
        parser.error("Budgets must be distinct positive integers")
    output.mkdir(parents=True, exist_ok=False)
    print("Execution device: CPU (selection from precomputed scores)", flush=True)
    metadata = dict(
        status="RUNNING", execution_device="CPU", seed=None,
        determinism="No RNG; utility, relevance, original rank, then passage ID resolve ties",
        started_utc=datetime.now(timezone.utc).isoformat(), python=platform.python_version(),
        input_path=str(source), method=args.method, variant=args.variant, budgets=args.budgets,
        scope="New selection traces only; no model generation, scoring or historical replay")
    try:
        metadata["input_sha256"] = file_hash(source)
        metadata["source_sha256"] = {
            path.name: file_hash(path) for path in sorted(Path(__file__).parent.glob("*.py"))}
        metadata["dependencies"] = {"nltk": importlib.metadata.version("nltk")}
        save_json(output / "run_manifest.json", metadata)
        seen, observations = set(), 0
        with source.open(encoding="utf-8") as handle, (output / "selections.jsonl").open(
                "x", encoding="utf-8", newline="\n") as target:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                query, candidates, scores = parse_record(json.loads(line))
                if query.query_id in seen:
                    raise ValueError(f"Duplicate query ID at line {line_number}")
                seen.add(query.query_id)
                if max(args.budgets) > len(candidates):
                    raise ValueError(f"Candidate shortfall for {query.query_id}; no silent budget reduction")
                features = prepare_features(query, candidates, scores) if args.variant else None
                for budget in args.budgets:
                    if args.variant:
                        trace = select_features(candidates, features, budget, BY_NAME[args.variant])
                    elif args.method == "mrag_adapter":
                        trace = [asdict(step) for step in select_mrag_adapter(query, candidates, scores, budget)]
                    else:
                        trace = [asdict(step) for step in select(query, candidates, scores, budget, args.method)]
                    row = dict(query_id=query.query_id, k=budget, method=args.variant or args.method,
                               selection_trace=trace, input_record_sha256=hash_json(json.loads(line)))
                    target.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
                    observations += 1
                target.flush()
        if not seen:
            raise ValueError("Input contains no query records")
        if file_hash(source) != metadata["input_sha256"]:
            raise ValueError("Input changed during execution")
        summary = dict(metadata, status="COMPLETE", queries=len(seen), logical_records=observations,
                       completed_utc=datetime.now(timezone.utc).isoformat(),
                       selections_sha256=file_hash(output / "selections.jsonl"))
        save_json(output / "execution_summary.json", summary)
        print(json.dumps({"status": "COMPLETE", "queries": len(seen), "output": str(output)}))
    except Exception:
        (output / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
        save_json(output / "execution_summary.json", dict(
            metadata, status="FAILED", completed_utc=datetime.now(timezone.utc).isoformat(),
            error_log="error.log", partial_outputs_are_not_results=True))
        raise
