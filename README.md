# Temporal Evidence Selection Under Passage Budgets

Research implementation for **Temporal Mention Proxies for Evidence Selection Under Passage Budgets**, from the project *Temporal Awareness Under Retrieval Budgets: An Empirical Study of Evidence Selection for Memory-Augmented Question Answering*.

This repository brings the method into one Python package and presents the existing corrected paper results. It contains implementation code, curated result artifacts and this README. Model weights, benchmark source data, passage text, indexes, prompts, private annotation mappings, manuscript files and research-management scripts are excluded.

## Paper summary

Memory-augmented question answering must choose a small evidence set before a reader generates an answer. For time-constrained questions, evidence relevance alone may miss temporal cues, while dates mentioned in a passage may concern an unrelated event. We study how a fixed greedy selector behaves when it combines semantic relevance, a date-mention compatibility proxy (CT), and incremental category coverage (ICS) under passage budgets.

The main study uses a fixed 1,000-question TempRAGEval population, shared candidate pools, and budgets **K = 1, 3, 5, 10, 20**. It compares retrieval and selection baselines, evaluates Qwen and Phi reader pipelines, and separates direct CT scoring, temporal category coverage, missing-component normalization, full versus reader-visible feature extraction, and evidence order. A frozen external TempReason L2 sample contains 500 questions from 500 subjects, evaluated at K = 1, 3, 5.

The original superiority hypotheses H1 and H2 are unsupported. The clearest bounded result is that removing direct CT improves Phi answer agreement at low budgets; the direction recurs on the external sample. Controlled interventions show that CT scoring and temporal coverage can have different effects. These findings concern this selector and its reader pipelines, rather than a general temporal-reasoning advantage.

## Main findings

All values below use the corrected answer-scoring contract. F1 means token F1; effects and confidence intervals are **percentage points**. Low budget means the within-question average over K = 1, 3, 5.

| Finding | Estimate [95% CI] | Evidence |
| --- | --- | --- |
| Original Qwen BAEA minus relevance, low K | −0.937 [−3.199, +1.392]; Holm p = 1.000 | [Table S2](results/tables/Table_S2.csv) |
| Phi historical No-CT minus BAEA, low K | +5.053 [+2.723, +7.446]; original five-test Holm p = 0.000500 | [Table S4](results/tables/Table_S4.csv) |
| Phi CT removal, fixed denominator | +3.806 [+1.244, +6.361]; original seven-test Holm p = 0.0184 | [Table 1](results/tables/Table_1.csv) |
| Phi temporal category on minus off, direct CT off | +2.288 [+1.324, +3.292]; original seven-test Holm p = 0.0007 | [Table 1](results/tables/Table_1.csv) |
| Phi CT-by-category interaction | −2.429 [−3.445, −1.433]; original seven-test Holm p = 0.0007 | [Table 1](results/tables/Table_1.csv) |
| External Phi No-CT minus BAEA | +8.374 [+6.135, +10.772] | [Table 2](results/tables/Table_2.csv) |
| External Qwen No-CT minus BAEA | +2.722 [+1.016, +4.397] | [Table 2](results/tables/Table_2.csv) |

On the external sample, Phi BAEA/No-CT mean F1 is 18.166/26.540 and Qwen is 7.684/10.405. External intervals are pointwise subject-bootstrap intervals; Phi is primary, Qwen secondary, and no external p-value family was specified. The historical No-CT and fixed-denominator CT-removal conditions have identical external results; they are not independent replications.

Inference families must remain separate. The original seven-test support for isolated CT removal does **not** persist under the expanded 22-case multiplier sensitivity: the retained Holm value is 0.056249 ([Table S18](results/tables/Table_S18.csv)). Linked normalization contrasts are algebraic sign reversals. A reader interaction is not established.

The exploratory temporal passage assessment was approved by one researcher for all 933 existing tasks, retaining ten unresolved entries. It is not independent historical-truth validation. The paper does not establish reduced hallucination, universal retrieval superiority, or a temporal-validity mechanism for the No-CT gain. Current claim boundaries are recorded in [current_claim_scope.json](results/summaries/current_claim_scope.json).

## Method

Each query has a shared candidate pool. BGE relevance is min-max normalized within that pool; a constant array maps to 0.5. CT measures explicit date-mention compatibility with the parsed query constraint and may be unavailable. ICS rewards newly covered query categories: lexical entity, lexical relation and temporal. Temporal coverage is itself a proxy derived from CT availability and positivity.

At each greedy step, the default utility is:

```text
u(p | S) = [0.5 R(p) + 0.3 A_CT(p) CT(p) + 0.2 A_ICS ICS(p | S)]
           / [0.5 + 0.3 A_CT(p) + 0.2 A_ICS]
```

Here an availability indicator is one when that component is available and active. Unknown CT is distinct from measured zero. Ties resolve by utility, relevance, original candidate rank, then passage ID. Answers and gold evidence are excluded from selection inputs.

**No-CT removes the direct CT term and renormalizes available weights; it retains temporal ICS.** The factorial implementation independently switches CT scoring, the temporal category and available/fixed normalization. Category deletion retains the original category denominator unless the explicit lexical-rescaling variant is chosen. Visibility conditions independently choose full (F) or reader-visible (V) relevance, CT and ICS.

Baselines include BM25 order, semantic relevance, latest mentioned date, a relevance/date hybrid, MMR and an MRAG coefficient adapter. The adapter omits MRAG's summarization and sentence-retrieval pipeline and must not be described as a full MRAG reproduction.

## Package structure

```text
baea/
  __init__.py          Public selection API
  __main__.py          python -m baea entry point
  pipeline.py          Portable selection with saved traces and provenance
  data.py              Query/label boundary and benchmark loader
  retrieval.py         Disk-backed SQLite FTS5 BM25
  pools.py             Candidate records and pool integrity contracts
  temporal.py          Explicit query-date parsing
  signals.py           Date mentions, CT and lexical/temporal categories
  allocation.py        Greedy selector and shared-pool baselines
  interventions.py     Factorial components and CT control transformations
  visibility.py        Full/visible text feature switches
  mrag_adapter.py      Explicitly bounded coefficient adaptation
  embeddings.py        Local CUDA BGE encoder
  reader.py            Qwen reader and passage/title token caps
  phi.py               Phi on exact source-visible evidence
  attention.py         Repeated-KV SDPA backend
  checkpoint.py        Bounded-memory safetensors I/O and state fingerprint
  scoring.py           Corrected main/external answer scoring
results/
  tables/              All 26 exported paper tables
  summaries/           Detailed contrasts, robustness, ordering and claim scope
  figures/             Existing paper figures, PNG format
  provenance/          Source identities, captions and historical validation
```

No phase-numbered execution scripts or historical workspace gates are needed to import the package. The method is organized by responsibility rather than research chronology.

## Environment and dependencies

Use Python 3.13.3 to match the recorded research environment. The selection command requires **NLTK** (Porter stemming, no downloaded NLTK corpus). MMR and permutation controls additionally use NumPy. Model inference additionally requires a CUDA-enabled PyTorch build, Transformers, bitsandbytes and safetensors.

The archived reader contracts record torch `2.6.0+cu124`, transformers `5.9.0`, bitsandbytes `0.50.2`, and numpy `2.2.5`. These are recorded provenance, not a newly tested installation recipe. The historical numerical replay environment separately records numpy `2.2.5`, scipy `1.15.3`, and threadpoolctl `3.6.0`; those replay dependencies are not needed for the selection-only command. This release intentionally has no non-Python dependency/configuration files.

For a selection-only environment, run these commands manually from this repository's root:

```powershell
python -m venv ..\temporal-selection-env
..\temporal-selection-env\Scripts\python.exe -m pip install nltk
```

CUDA is required by both included reader classes and the BGE encoder; they fail explicitly when unavailable. The selection-only command uses CPU because it consumes precomputed scores and performs lightweight parsing and greedy selection. Every run reports its device and saves it in metadata. Model inference is local-only and does not download weights. Large GPU jobs must be launched manually by the researcher.

## Running evidence selection

Prepare an external JSONL file with one object per question and exactly these top-level fields:

```text
query: {query_id: string, question: string, time_relation: string}
candidates: list of {
  passage_id: string, rank: integer, source_rowid: integer,
  score: finite BM25 score, title: string, text: string,
  section: string, content_sha256: string
}
relevance_scores: list of finite precomputed semantic scores
```

Candidate ranks start at one and follow input order. `score` is the retrieval score; `relevance_scores` is the separate semantic array. `content_sha256` is `baea.retrieval.hash_json({"id": passage_id, "title": title, "text": text, "section": section})`. Arrays must align, passage IDs must be distinct, and each pool must meet the maximum requested budget. Use `baea.pools.load_pool_cache` when loading a historical pool: the portable command checks individual records but does not replace the historical corpus/pool manifest checks.

After saving your input as `..\selection_inputs.jsonl`, the manual command is:

```powershell
..\temporal-selection-env\Scripts\python.exe -B -m baea --input ..\selection_inputs.jsonl --output ..\selection_run_001 --method baea_fixed --budgets 1 3 5 10 20
```

For the factorial No-CT condition, replace `--method baea_fixed` with `--variant C0_T1_available` and choose a new output directory. `--help` lists other methods and variants. MMR is a library API because it additionally requires aligned passage vectors. Visibility interventions use `baea.visibility.select_features` on prepared F/V arrays; the command does not manufacture visible semantic features.

Outputs are `run_manifest.json`, `selections.jsonl` and `execution_summary.json`. Failures additionally save `error.log` and mark partial outputs as unusable. Completion requires `execution_summary.json` with `status: COMPLETE`. Existing output directories are refused, and outputs must be outside this repository. Inputs and implementation sources are hashed; deterministic selection uses no RNG. A failed/interrupted selection run can be restarted with a new output directory; this command does not claim checkpoint resume.

The Python API is also available directly:

```python
from baea import SelectionQuery, Candidate, select
from baea.interventions import BY_NAME, prepare_features, select_features

# query, candidates and semantic_scores come from your validated input pool.
trace = select(query, candidates, semantic_scores, k=5, method="baea_fixed")
features = prepare_features(query, candidates, semantic_scores)
no_ct = select_features(candidates, features, 5, BY_NAME["C0_T1_available"])
```

`BGEEncoder.score` expects the question and a list of prepared passage strings. `QwenReader.answer` takes `SelectionQuery` and ordered `Candidate` objects. `PhiReader.answer` takes the query and ordered dictionaries containing exact source-visible `passage_id`, `title`, `text`; it does not cap those strings again. For a matched-reader comparison, derive Phi's input from the original Qwen-visible strings, rather than recapping the full passages with a different tokenizer.

The main scoring API is `baea.scoring.score(prediction, raw_answer_field)`: it splits only the exact separator `" | "`, applies the pinned MRAG NFD normalization and maximizes over alternatives. TempReason uses `external_score(prediction, official_answer_list)` without Unicode NFD or pipe splitting. Score functions return fractions; published tables generally express percentages or percentage-point effects. The historical literal-answer scorer is intentionally excluded.

## Results and provenance

Start with [Table 1](results/tables/Table_1.csv), [Table 2](results/tables/Table_2.csv), [original Qwen curves](results/tables/Table_S1.csv), [Phi ablation curves](results/tables/Table_S3.csv), and [robustness sensitivity](results/tables/Table_S18.csv). Full captions and coverage notes for all tables are in [table_coverage.json](results/provenance/table_coverage.json).

![Paper Figure 1](results/figures/Figure_1.png)

The [source manifest](results/provenance/release_manifest.json) records source-to-release mappings and SHA-256 hashes. Tables and figures are copied from the corrected review package without recomputing or selecting new results. Detailed summaries retain explicitly named historical columns for traceability; use `corrected_*` columns where present, and the unprefixed corrected estimates in robustness/ordering summaries. Historical fields do not override the current claim scope.

[Historical CPU validation](results/provenance/historical_cpu_validation.json) records the earlier review package's PASS for derived-score replay, including 360,440 main-study logical records and 9,000 external records. Repeated condition/budget records are not independent questions. That receipt applies to the original package and its numerical inputs, **not** to this refactored implementation. The full numerical replay code and derived matrices are outside this method-only release; these tables alone do not provide end-to-end reproduction.

Validation status of this copy:

- **STATICALLY_VERIFIED:** source dependencies and selected artifacts inspected; exported copies and hashes checked with filesystem utilities.
- **PENDING_USER_EXECUTION:** syntax/import/runtime checks for the reorganized implementation. No project code or tests were executed while preparing this copy.
- **UNVERIFIED:** end-to-end regeneration with this refactor and any newly obtained model state. The original Qwen realized-state fingerprint was not recorded and cannot be recovered by a later rerun.

For a manual syntax check in the selection environment:

```powershell
..\temporal-selection-env\Scripts\python.exe -B -m compileall -q baea *> ..\temporal_selection_compile.log
```

Inspect the exit status and the saved log. `compileall` creates `__pycache__` files; remove generated caches before uploading, or use an external checkout for validation. A syntax check is not a scientific reproduction or a numerical-equivalence test.

## External assets

External assets must be obtained separately through their providers. Frozen identities recorded in the research package are:

| Asset | Recorded revision |
| --- | --- |
| TempRAGEval | `7990c282025ae18623b14b906971f1bdb6690096` |
| TempReason | `1646dea364ac667dd6098646da7d6638de00cc71` |
| BAAI/bge-small-en-v1.5 | `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` |
| Qwen/Qwen2.5-7B-Instruct | `a09a35458c702b33eeacc393d103063234e8bc28` |
| microsoft/Phi-3.5-mini-instruct | `2fe192450127e6a83f7441aef6e3ca586c338b77` |

The original Atlas Wikipedia text corpus has 33,176,581 passages. No source dataset, corpus, model, or raw prediction archive is redistributed here. Provider access conditions and rights remain applicable. No project-code license has been selected in this copy; preparing this directory does not publish it, assign a license, or create a repository URL/DOI.

## Upload scope

Use **this directory** as the GitHub repository root. Do not initialize Git in the parent research workspace for this release. The prepared payload consists only of `baea/*.py`, `results/**`, and `README.md`. Keep virtual environments, caches, datasets, model directories and newly generated runs outside the upload. No commit, push or remote publication was performed during preparation.
