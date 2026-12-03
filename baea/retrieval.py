"""Disk-backed SQLite FTS5 BM25 with immutable raw corpus offsets.

This is the BM25 prototype route permitted by P6. It is not a reproduction of
MRAG's supplied Contriever outputs. Full indexing is resumable at commit points.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import platform
from pathlib import Path
import re
import shutil
import sqlite3
import time
import unicodedata
from typing import Iterator

from .data import SelectionQuery, dataset_view, load_examples

RETRIEVER_VERSION = 'sqlite-fts5-bm25-v1'
TOKENIZER = 'porter unicode61 remove_diacritics 2'
STOPWORDS = frozenset('a an the and or of to for with at by on in is are was were be been being '
                     'do does did have has had can could will would shall should may might '
                     'who whom whose what which when where why how this that these those '
                     'it its he she they their his her we our you your'.split())


def hash_json(value: object) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def passage_fields(value: dict) -> dict:
    if not isinstance(value, dict):
        raise ValueError('Corpus record must be an object')
    for field in ('id', 'title', 'text'):
        if not isinstance(value.get(field), str):
            raise ValueError(f'Corpus field {field} must be a string')
    if not value['id'].strip() or not value['text'].strip():
        raise ValueError('Empty corpus ID or text')
    if 'section' in value and not isinstance(value['section'], str):
        raise ValueError('Corpus section must be a string when present')
    return {key: value[key] for key in ('id', 'title', 'text', 'section') if key in value}


def search_expression(question: str) -> str:
    tokens = re.findall(r'[^\W_]+', unicodedata.normalize('NFKC', question).lower())
    terms = sorted(set(token for token in tokens if token not in STOPWORDS))
    if not terms:
        terms = sorted(set(tokens))
    # Tokens contain no query operators or quotes; each is an independent OR term.
    return ' OR '.join('"' + term + '"' for term in terms)


@contextmanager
def connect_index(path: Path) -> Iterator[sqlite3.Connection]:
    connection = sqlite3.connect(path)
    connection.execute('PRAGMA cache_size=-65536')
    connection.execute('PRAGMA temp_store=FILE')
    connection.execute('PRAGMA synchronous=NORMAL')
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def get_meta(connection: sqlite3.Connection) -> dict:
    return {key: json.loads(value) for key, value in connection.execute('SELECT key,value FROM metadata')}


def set_meta(connection: sqlite3.Connection, **values: object) -> None:
    connection.executemany('INSERT OR REPLACE INTO metadata(key,value) VALUES (?,?)',
                           [(key, json.dumps(value, sort_keys=True)) for key, value in values.items()])


def build_index(corpus: Path, index: Path, *, scope: str, corpus_sha256: str,
                batch_size: int = 5000, max_new_rows: int | None = None,
                min_free_bytes: int = 8 * 1024**3) -> dict:
    if batch_size <= 0 or max_new_rows is not None and max_new_rows <= 0:
        raise ValueError('Positive batch size and row limit required')
    if not re.fullmatch('[0-9a-f]{64}', corpus_sha256):
        raise ValueError('A verified corpus SHA-256 is required')
    index.parent.mkdir(parents=True, exist_ok=True)
    identity = {'corpus_path': str(corpus.resolve()), 'corpus_bytes': corpus.stat().st_size,
                'corpus_mtime_ns': corpus.stat().st_mtime_ns, 'corpus_sha256': corpus_sha256,
                'scope': scope, 'retriever_version': RETRIEVER_VERSION,
                'sqlite_version': sqlite3.sqlite_version, 'tokenizer': TOKENIZER}
    started = time.monotonic()
    last_report = started
    with connect_index(index) as connection:
        connection.execute('CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL)')
        meta = get_meta(connection)
        if not meta:
            connection.execute('CREATE TABLE documents(rowid INTEGER PRIMARY KEY, passage_id TEXT UNIQUE NOT NULL, offset INTEGER NOT NULL, length INTEGER NOT NULL)')
            connection.execute(f"CREATE VIRTUAL TABLE passages USING fts5(title,text,content='',tokenize='{TOKENIZER}',columnsize=1,detail=full)")
            connection.execute("INSERT INTO passages(passages,rank) VALUES ('rank','bm25(1.0,1.0)')")
            set_meta(connection, **identity, rows=0, next_offset=0, state='building',
                     execution_device='CPU',
                     python_version=platform.python_version(),
                     cumulative_build_seconds=0.0, column_weights=[1.0, 1.0],
                     tie_break='ascending_corpus_rowid', stopwords=sorted(STOPWORDS))
            connection.commit()
            meta = get_meta(connection)
        for key, value in identity.items():
            if meta.get(key) != value:
                raise ValueError(f'Index/corpus identity mismatch: {key}')
        if meta['state'] == 'complete':
            return meta
        rows, initial_rows, offset = meta['rows'], meta['rows'], meta['next_offset']
        with corpus.open('rb') as handle:
            handle.seek(offset)
            while True:
                if max_new_rows is not None and rows - initial_rows >= max_new_rows:
                    state = 'building'
                    break
                raw = handle.readline()
                if not raw:
                    state = 'complete'
                    break
                passage = passage_fields(json.loads(raw))
                title = passage['title']
                if passage.get('section'):
                    title += ': ' + passage['section']
                rows += 1
                connection.execute('INSERT INTO documents VALUES (?,?,?,?)',
                                   (rows, passage['id'], offset, len(raw)))
                connection.execute('INSERT INTO passages(rowid,title,text) VALUES (?,?,?)',
                                   (rows, title, passage['text']))
                offset += len(raw)
                if (rows - initial_rows) % batch_size == 0:
                    set_meta(connection, rows=rows, next_offset=offset, state='building',
                             cumulative_build_seconds=meta['cumulative_build_seconds'] + time.monotonic() - started)
                    connection.commit()
                    if time.monotonic() - last_report >= 20:
                        print(json.dumps({'stage': 'indexing', 'rows': rows, 'source_bytes_indexed': offset,
                                          'index_bytes': index.stat().st_size,
                                          'elapsed_seconds_this_invocation': round(time.monotonic()-started, 2)}), flush=True)
                        last_report = time.monotonic()
                    if shutil.disk_usage(index.parent).free < min_free_bytes:
                        raise RuntimeError('Disk reserve reached; committed index retained for resume')
            if state == 'complete':
                connection.execute("INSERT INTO passages(passages) VALUES ('integrity-check')")
            set_meta(connection, rows=rows, next_offset=offset, state=state,
                     cumulative_build_seconds=meta['cumulative_build_seconds'] + time.monotonic() - started)
            connection.commit()
        return get_meta(connection)


def retrieve(connection: sqlite3.Connection, corpus_handle, question: str, n: int) -> list[dict]:
    if type(n) is not int or n <= 0:
        raise ValueError('N must be a positive integer')
    expression = search_expression(question)
    if not expression:
        return []
    hits = connection.execute(
        'SELECT rowid,rank FROM passages WHERE passages MATCH ? ORDER BY rank,rowid LIMIT ?',
        (expression, n)).fetchall()
    candidates = []
    for rank, (rowid, raw_score) in enumerate(hits, 1):
        passage_id, offset, length = connection.execute(
            'SELECT passage_id,offset,length FROM documents WHERE rowid=?', (rowid,)).fetchone()
        corpus_handle.seek(offset)
        passage = passage_fields(json.loads(corpus_handle.read(length)))
        if passage['id'] != passage_id or not math.isfinite(raw_score):
            raise ValueError('Corpus offset/ID or score integrity failure')
        candidates.append({'passage_id': passage_id, 'rank': rank, 'source_rowid': rowid, 'score': -raw_score,
                           'title': passage['title'], 'text': passage['text'],
                           'section': passage.get('section', ''),
                           'content_sha256': hash_json(dict(passage, section=passage.get('section', '')))})
    return candidates


def export_pools(corpus: Path, index: Path, queries: list[SelectionQuery], output: Path,
                 n: int, *, dataset_sha256: str | None = None, dataset_view_name: str | None = None) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    timings, shortfalls = [], []
    reused = 0
    implementation_hashes = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                             for name in ('retrieval.py', 'pools.py', 'data.py')}
    if len({query.query_id for query in queries}) != len(queries):
        raise ValueError('Duplicate query IDs')
    with connect_index(index) as connection, corpus.open('rb') as handle:
        meta = get_meta(connection)
        if meta['state'] != 'complete':
            raise ValueError('Cannot export pools from an incomplete index')
        if str(corpus.resolve()) != meta['corpus_path'] or corpus.stat().st_size != meta['corpus_bytes'] or corpus.stat().st_mtime_ns != meta['corpus_mtime_ns']:
            raise ValueError('Corpus/index identity changed')
        cache_identity = {'corpus_sha256':meta['corpus_sha256'], 'scope':meta['scope'],
                          'retriever_version':meta['retriever_version'], 'sqlite_version':meta['sqlite_version'],
                          'tokenizer':meta['tokenizer'], 'column_weights':meta['column_weights'],
                          'dataset_sha256':dataset_sha256, 'n':n, 'implementation_sha256':implementation_hashes}
        checkpoint = output/'query_checkpoints'/hash_json(cache_identity)
        checkpoint.mkdir(parents=True,exist_ok=True)
        temporary = output / 'pools.jsonl.partial'
        with temporary.open('w', encoding='utf-8') as target:
            for query in queries:
                selection_input = {'query_id': query.query_id, 'question': query.question,
                                   'time_relation': query.time_relation}
                input_hash = hash_json(selection_input)
                saved = checkpoint/(input_hash+'.json')
                if saved.exists():
                    packed = json.loads(saved.read_text(encoding='utf-8'))
                    record, seconds = packed['record'], packed['retrieval_seconds']
                    if record['query_id'] != query.query_id or record['selection_input_sha256'] != input_hash or record['requested_n'] != n or hash_json(record['candidates']) != record['candidates_sha256']:
                        raise ValueError('Query checkpoint integrity mismatch')
                    if type(seconds) not in (int,float) or not math.isfinite(seconds) or seconds < 0:
                        raise ValueError('Invalid checkpoint timing')
                    candidates = record['candidates']
                    reused += 1
                else:
                    started = time.monotonic()
                    candidates = retrieve(connection, handle, query.question, n)
                    seconds = time.monotonic()-started
                    record = {'query_id': query.query_id, 'selection_input_sha256': input_hash,
                              'requested_n': n, 'candidates': candidates,
                              'candidates_sha256': hash_json(candidates)}
                    atomic = saved.with_suffix('.partial')
                    atomic.write_text(json.dumps({'record':record,'retrieval_seconds':seconds},ensure_ascii=False,
                                                  sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
                    atomic.replace(saved)
                timings.append(seconds)
                if len(candidates) != n:
                    shortfalls.append({'query_id': query.query_id, 'requested_n': n, 'actual_n': len(candidates)})
                target.write(json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False)+'\n')
                if len(timings) == 1 or len(timings) % 25 == 0:
                    print(json.dumps({'stage': 'retrieval', 'queries_done': len(timings),
                                      'queries_total': len(queries), 'seconds': sum(timings),
                                      'queries_reused':reused}), flush=True)
        temporary.replace(output / 'pools.jsonl')
    pools_sha = hashlib.sha256((output/'pools.jsonl').read_bytes()).hexdigest()
    manifest = {'artifact_type': 'candidate_pool_cache', 'scope': meta['scope'],
                'execution_device': 'CPU',
                'status': 'complete' if not shortfalls else 'shortfalls_require_resolution',
                'retriever': meta, 'index_bytes': index.stat().st_size,
                'query_count': len(queries), 'n': n, 'shortfalls': shortfalls,
                'dataset_sha256': dataset_sha256, 'dataset_view': dataset_view_name,
                'query_representation': 'original_question_text_no_temporal_rewrite',
                'implementation_sha256': implementation_hashes, 'queries_reused_this_invocation':reused,
                'query_inputs_sha256': hash_json([{'query_id': q.query_id, 'question': q.question,
                                                  'time_relation': q.time_relation} for q in queries]),
                'pools_file_sha256': pools_sha,
                'retrieval_seconds': sum(timings),
                'query_seconds_min': min(timings) if timings else None,
                'query_seconds_max': max(timings) if timings else None,
                'qa_results_generated': False}
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True)+'\n', encoding='utf-8')
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    build = commands.add_parser('build')
    build.add_argument('--corpus-manifest', type=Path, required=True)
    build.add_argument('--index', type=Path, required=True)
    build.add_argument('--max-new-rows', type=int)
    export = commands.add_parser('export')
    export.add_argument('--corpus', type=Path, required=True)
    export.add_argument('--index', type=Path, required=True)
    export.add_argument('--dataset', type=Path, default=Path('TempRAGEval-Dataset/test.csv'))
    export.add_argument('--view', choices=('standard','full'), default='standard')
    export.add_argument('--query-limit', type=int)
    export.add_argument('--output', type=Path, required=True)
    export.add_argument('--n', type=int, default=100)
    args = parser.parse_args()
    print('Execution device: CPU (SQLite FTS5 and file I/O)', flush=True)
    if args.command == 'build':
        acquisition = json.loads(args.corpus_manifest.read_text(encoding='utf-8'))
        corpus = Path(acquisition['path'])
        if corpus.stat().st_size != acquisition['local_bytes'] or corpus.stat().st_mtime_ns != acquisition['local_mtime_ns']:
            raise ValueError('Acquisition manifest/file mismatch')
        report = build_index(corpus, args.index, scope=acquisition['scope'],
                             corpus_sha256=acquisition['local_sha256'], max_new_rows=args.max_new_rows)
    else:
        examples = dataset_view(load_examples(args.dataset), args.view)
        queries = [example.selection for example in examples]
        if args.query_limit is not None:
            if args.query_limit <= 0:
                raise ValueError('Positive query limit required')
            queries = queries[:args.query_limit]
        report = export_pools(args.corpus, args.index, queries, args.output, args.n,
                              dataset_sha256=hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
                              dataset_view_name=args.view)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
