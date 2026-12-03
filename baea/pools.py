"""Validate cached selection inputs before comparing evidence allocation methods."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

from .data import SelectionQuery
from .retrieval import hash_json


@dataclass(frozen=True)
class Candidate:
    passage_id: str
    rank: int
    source_rowid: int
    score: float
    title: str
    text: str
    section: str
    content_sha256: str


def selection_payload(query: SelectionQuery) -> dict:
    return {'query_id': query.query_id, 'question': query.question, 'time_relation': query.time_relation}


def load_pool_cache(directory: Path, queries: list[SelectionQuery], *,
                    require_full_corpus: bool = True, allow_shortfalls: bool = False,
                    dataset_sha256: str | None = None) -> dict[str, tuple[Candidate, ...]]:
    manifest = json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
    if require_full_corpus and manifest.get('scope') != 'full_text_only':
        raise ValueError('Technical pilot corpus cannot be used for full-corpus evaluation')
    if manifest.get('retriever', {}).get('state') != 'complete':
        raise ValueError('Incomplete index')
    if dataset_sha256 is not None and manifest.get('dataset_sha256') != dataset_sha256:
        raise ValueError('Dataset provenance mismatch')
    if manifest.get('query_inputs_sha256') != hash_json([selection_payload(q) for q in queries]):
        raise ValueError('Selection query inputs changed')
    if len({q.query_id for q in queries}) != len(queries):
        raise ValueError('Duplicate requested query IDs')
    n = manifest.get('n')
    if type(n) is not int or n <= 0:
        raise ValueError('Invalid target N')
    path = directory/'pools.jsonl'
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8*1024**2), b''):
            digest.update(block)
    if digest.hexdigest() != manifest.get('pools_file_sha256'):
        raise ValueError('Pool file hash mismatch')
    expected = {q.query_id: q for q in queries}
    result, content_by_id, rowid_by_id, id_by_rowid, shortfalls = {}, {}, {}, {}, []
    record_fields = {'query_id', 'selection_input_sha256', 'requested_n', 'candidates', 'candidates_sha256'}
    candidate_fields = set(Candidate.__dataclass_fields__)
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            record = json.loads(line)
            if set(record) != record_fields:
                raise ValueError('Unexpected pool fields (labels and diagnostic metadata are forbidden)')
            query_id = record['query_id']
            if query_id not in expected or query_id in result:
                raise ValueError('Unknown or duplicate pool query ID')
            if record['selection_input_sha256'] != hash_json(selection_payload(expected[query_id])):
                raise ValueError('Query input hash mismatch')
            raw = record['candidates']
            if not isinstance(raw, list) or record['requested_n'] != n or len(raw) > n:
                raise ValueError('Invalid candidate count')
            if hash_json(raw) != record['candidates_sha256']:
                raise ValueError('Candidate list hash mismatch')
            if len(raw) != n:
                shortfalls.append({'query_id': query_id, 'requested_n': n, 'actual_n': len(raw)})
                if not allow_shortfalls:
                    raise ValueError('Candidate shortfall; no padding or silent query removal permitted')
            seen, candidates, previous = set(), [], None
            for rank, item in enumerate(raw, 1):
                if set(item) != candidate_fields:
                    raise ValueError('Unexpected candidate fields')
                if not all(isinstance(item[key], str) for key in ('passage_id','title','text','section','content_sha256')):
                    raise ValueError('Candidate text/ID fields must be strings')
                if not item['passage_id'].strip() or not item['text'].strip() or item['passage_id'] in seen:
                    raise ValueError('Duplicate or empty passage ID/text')
                if type(item['rank']) is not int or item['rank'] != rank or type(item['source_rowid']) is not int or item['source_rowid'] <= 0:
                    raise ValueError('Invalid candidate rank/row ID')
                if type(item['score']) not in (int,float) or not math.isfinite(item['score']):
                    raise ValueError('Nonfinite or nonnumeric retrieval score')
                sort_key = (-item['score'], item['source_rowid'])
                if previous is not None and sort_key < previous:
                    raise ValueError('Rank or tie order mismatch')
                previous = sort_key
                payload = {'id': item['passage_id'], 'title': item['title'],
                           'text': item['text'], 'section': item['section']}
                if hash_json(payload) != item['content_sha256']:
                    raise ValueError('Passage content hash mismatch')
                if item['passage_id'] in content_by_id and content_by_id[item['passage_id']] != item['content_sha256']:
                    raise ValueError('Passage ID maps to different content across queries')
                if item['passage_id'] in rowid_by_id and rowid_by_id[item['passage_id']] != item['source_rowid']:
                    raise ValueError('Passage ID maps to different source rows')
                if item['source_rowid'] in id_by_rowid and id_by_rowid[item['source_rowid']] != item['passage_id']:
                    raise ValueError('Source row maps to different passage IDs')
                content_by_id[item['passage_id']] = item['content_sha256']
                rowid_by_id[item['passage_id']] = item['source_rowid']
                id_by_rowid[item['source_rowid']] = item['passage_id']
                seen.add(item['passage_id'])
                candidates.append(Candidate(**item))
            result[query_id] = tuple(candidates)
    if set(result) != set(expected) or len(result) != manifest.get('query_count'):
        raise ValueError('Requested benchmark query set is incomplete')
    if shortfalls != manifest.get('shortfalls'):
        raise ValueError('Shortfall manifest mismatch')
    expected_status = 'shortfalls_require_resolution' if shortfalls else 'complete'
    if manifest.get('status') != expected_status:
        raise ValueError('Manifest completion state mismatch')
    return result


