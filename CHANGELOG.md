# Changelog

All notable changes to Fortis, traced from the initial commit (2026-09-21)
to the current build. Each version below is tagged in git (`v0.1.0` …
`v0.12.0`) at the commit that marks its release. Format loosely follows
[Keep a Changelog](https://keepachangelog.com/).

## [0.12.0] — 2026-12-14

RAG quick wins from the performance/output-quality review. Evidence in the
existing eval runs: 4B answers averaged ~1,310 tokens (19.6 s p50 on GPU),
only 34–43% of sentences were grounded, and grounding did not improve with
model size, so the prompt and retrieved context were the bottleneck rather
than the model.

### Fixed
- **Chat prompts could overflow the model's context window.**
  `MAX_CONTEXT_TOKENS` was defined but never enforced. The prompt (persona,
  up to 16 history turns, ~3,300 tokens of excerpts) plus a 2,048-token
  reply reservation outgrew `n_ctx=8192` after a few turns, and a 4096
  context (the low-RAM fallback) could fail on the first question with
  documents. `build_chat_messages` now budgets the whole prompt with the
  loaded model's own tokenizer (conservative 3 chars/token estimate before a
  model loads) against `min(MAX_CONTEXT_TOKENS, n_ctx − chat reply cap −
  margin)`. It keeps the system prompt and question, reserves room for the
  latest exchange, drops the lowest-ranked excerpts first, then fills older
  history newest-first, capping long turns. An oversized pasted question is
  truncated with a visible marker instead of crashing the model call.
- **Chunks exceeded the embedding model's 512-token window.** Chunk sizes
  were estimated at 4 chars/token, so code and config chunks reached
  606–680 bge tokens and their tails were silently dropped from the
  embedding (and from the cross-encoder's window, which contributed to the
  reranker regression on code questions; see Measured). Chunks are now measured with the
  embedding model's own tokenizer (default 400 tokens, 60 overlap; the
  sample corpus now peaks at 401).
- **Chunking cut config and JSON files mid-token.** Files without blank
  lines (e.g. `iam-policy.json`) were split at raw character offsets, and
  the overlap was the last N characters of the previous chunk. Oversized
  blocks now split at line, then word boundaries (character splits only
  for whitespace-free runs such as minified JSON or base64), overlap is made
  of whole lines or words, and chunks remain verbatim spans of the source.
- **Filtered dense search could return no hits for an engagement.** Many
  identical vectors in the shared `user_documents` collection (repetitive
  logs, boilerplate pages) degraded Chroma's filtered HNSW search for
  *other* engagements: 5 matching rows returned 0 hits even at
  `n_results=1000`. Exact-duplicate chunks within an upload are now indexed
  once (`chunk_index` keeps the original position). When a filtered query
  comes back short, it falls back to an exact search over that engagement's
  vectors.
- **Streamed wrong refusals were shown and the retry was not saved.** When
  the model wrongly refused an on-topic question, `/chat/stream` streamed
  the refusal, appended the retried answer, and skipped persistence and
  telemetry. Output is now held back only while a reply still opens like a
  refusal ("I'm Fortis…", "Sorry…"); normal answers stream with no added
  delay. The retried answer replaces the refusal and is what gets saved.

- **Eval runners scored framework questions against an empty corpus.** The
  framework controls are seeded by app startup, which the runners bypass, so
  a fresh data store (such as `FORTIS_DATA_DIR=eval/.data`) left the
  framework collection empty. Every `framework_qa` item then silently
  scored 0. `_ensure_documents`, shared by the ablation, grounding,
  claim-support and model-sweep runners, now seeds the built-in corpus first
  and logs `seeded framework corpus: N controls`. It is idempotent and leaves
  frameworks that already have rows (including verbatim official texts)
  untouched. Verified on a fresh store: 367 controls seeded, framework
  recall@3 1.0 (was 0).

### Changed
- **Shorter chat answers.** Replies are capped at `FORTIS_CHAT_MAX_TOKENS`
  (default 1024, down from 2048), and the prompt asks for a direct answer
  first, under ~300 words unless the client asks for depth, a table, a
  diagram or a report. Report generation keeps its 3,072-token JSON budget.
- **Grammar-constrained JSON for reports.** `json_mode` calls pass
  `response_format={"type": "json_object"}` to llama.cpp, so the model
  cannot wrap the object in prose or fences. Malformed-JSON retries become
  rare. Older builds without `response_format` fall back to the previous
  unconstrained path.
- **Query condensation only for follow-ups.** The standard tier prepended the
  previous user turn to every message, which polluted retrieval after a
  topic switch. Self-contained questions are now used as-is. Short messages,
  continuations ("what about…", "and…") and back-references ("those", "it")
  are still condensed. At `full`, standalone questions skip the LLM rewrite
  entirely, and the rewrite is capped at 160 tokens.
- **BM25 splits camelCase identifiers.** `AllowSecretsManagerRead` or
  `GetSecretValue` is now indexed whole *and* as its parts (allow, secrets,
  manager, read…). A plain-language question such as "the secrets-manager
  statement" (golden item `iam-005`) can now reach an IAM statement that
  only names the service in identifiers. Underscore and punctuation
  splitting is unchanged.
- **Source-scoped retrieval metrics in the eval harness.** The merged ranking
  lists every document hit before any framework hit, so framework questions
  scored 0 at recall@5 and 1.0 at recall@10 in every mode, and abstention
  traps counted as 0. The ablation runner now also records
  `aggregate_scoped`: doc questions scored on document hits, framework
  questions on framework hits, traps excluded. `summary.md`, the RQ1 table
  in `eval/report.py` and `report.csv` show the scoped figures next to the
  legacy merged ones.
- `.env.example` documents `FORTIS_CHAT_MAX_TOKENS`, `CHUNK_SIZE_TOKENS` and
  `CHUNK_OVERLAP_TOKENS`.

### Measured
RAG ablation on the golden set (51 items, bge-small, framework corpus
seeded), old code versus this change. Doc questions are scored on
document hits. Framework questions are scored on framework hits (scoped
recall@3 is 1.0 at `standard` after the change).

| level | doc recall@3 | doc recall@5 | doc MRR | doc nDCG@5 | p50 |
| --- | --- | --- | --- | --- | --- |
| standard, before | 0.928 | 0.946 | 0.887 | 0.605 | 5 ms |
| **standard, after** | **0.928** | **0.946** | **0.892** | **0.648** | 7 ms |
| basic, before | 0.928 | 0.955 | 0.821 | 0.554 | 17 ms |
| basic, after | 0.824 | 0.919 | 0.830 | 0.571 | 17 ms |
| full + rerank, before | 0.883 | 0.883 | 0.820 | 0.555 | 6.5 s |
| full + rerank, after | 0.865 | 0.919 | 0.836 | 0.609 | 4.9 s |

- The default `standard` level keeps its recall and ranks evidence higher
  (nDCG@5 +0.043), now with every chunk inside the embedder's window.
- Dense-only `basic` loses recall@3 (0.928 → 0.824): smaller chunks carry
  less surrounding context for a pure vector match. It is not the default;
  parent/child (small-to-big) retrieval is the planned remedy.
- With chunks now fitting its window, the cross-encoder improves over its
  old self (recall@5 0.883 → 0.919), but it still does not beat `standard`
  and costs ~4.9 s per query on CPU. It stays opt-in.
- **Evaluated and dropped:** prefixing queries with bge's retrieval
  instruction lowered doc recall (standard recall@3 0.901 vs 0.878 without
  vs with; basic recall@5 0.919 vs 0.874), so it is not applied.
- The corpus is small (≈22 document chunks, 37 doc questions): one question
  moves recall by 0.027. Treat these as directional.

### Upgrade notes
- Chunking changes apply to documents uploaded from now on. Re-upload
  existing engagement documents (or re-ingest the eval engagement) to get
  the new chunk boundaries. Old chunks keep working but stay oversized.
- Baselines recorded before this change (answer length, latency, grounding)
  are not directly comparable with new runs.

### Tests
- 24 new offline tests: prompt-budget fitting, chunk boundaries and sizes,
  JSON grammar request, engine token helpers, BM25 identifier splitting
  (including the `iam-005` regression), follow-up detection, the stream
  refusal retry, duplicate collapse, the exact-search fallback, scoped eval
  metrics and framework seeding in the eval runners. Suite 458 → 482.
- The 1 MB ingestion stress test now uses numbered lines, since identical
  repeated lines collapse to one chunk by design. A dedicated test covers
  the repetitive-document case.

## [0.11.4] — 2026-12-11

### Added
- **GPU acceleration path for Blackwell-class machines.** `setup.ps1` now
  accepts `FORTIS_LLAMA_WHEEL_URL` to install a specific community
  llama-cpp-python wheel (verified import *and* GPU offload before writing
  the CUDA marker; an offload-incapable wheel falls back to the standard
  CUDA/CPU wheels). `setup.sh` applies the same verification.
- Engine offload detection falls back to the shipped CUDA backend DLL when
  `llama_supports_gpu_offload()` misreports. Verified on a 0.4.10+cu132
  build where the flag returned False while CUDA offloaded 3.4 GB to VRAM
  and generated at ~47 tok/s versus ~2 tok/s on CPU (Qwen3.5-4B).

### Verified
- RTX 5060 Laptop (driver 610.62): CUDA Toolkit 13.5 (runtime DLLs in
  `bin\x64`) + `llama_cpp_python-0.4.10+cu132-cp314` — full offload, offline
  suite 455 → 458 (3 new offload-detection regressions).

### Changed
- README: new "GPU acceleration (optional)" section with the toolkit/wheel
  recipe, and refreshed install/run steps.

## [0.11.3] — 2026-12-11

### Fixed
- **Evaluation harness isolation and resume correctness.**
  - Evaluation runners can now use their own data store
    (`FORTIS_DATA_DIR=eval/.data`, gitignored): eval engagements no longer
    appear in the app sidebar, cannot be deleted by accident, and never mix
    with client engagements. (A sidebar deletion of the eval engagement had
    caused the harness to silently recreate it and re-ingest documents
    mid-campaign.)
  - Recreating a missing eval engagement keeps its canonical id instead of
    prefixing the client slug twice (`fortis-eval-fortis-eval-ablation`).
  - Resuming a Stage-B run no longer re-appends already-judged entries to
    `partial.jsonl`, so checkpoint counts reflect unique items; earlier
    resumes inflated progress counts (21 unique items read as 41).
- 1 regression test for engagement recreation; suite 455 → 456.

## [0.11.2] — 2026-12-11

### Fixed
- **Honest GPU/offload reporting.** The engine now probes
  `llama_cpp.llama_supports_gpu_offload()`. A CPU-only wheel behind the
  stale `.llama-cuda-ok` marker previously reported "GPU: all layers
  offloaded (CUDA)" while generating every token on CPU. `hardware_status()`
  now returns `gpu_offload_supported`, forces `offload: cpu` and
  `offload_layers: 0` when the build cannot offload, and `_backend_wheel()`
  no longer reports "cuda" for a CPU build. Auto layer selection skips CUDA
  math (and the OOM ladder) on such builds, and the model load logs a clear
  "no GPU offload support" diagnostic.
- **Installers verify offload before writing the CUDA marker.**
  `setup.ps1` / `setup.sh` previously marked CUDA as OK when the wheel merely
  imported (a CUDA wheel can import while its runtime DLLs are missing, or a
  CPU fallback can be installed afterwards). They now require
  `llama_cpp.llama_supports_gpu_offload()` and only write `.llama-cuda-ok`
  for a verified CUDA build; Linux additionally gates the marker on the CUDA
  branch having succeeded.
- 4 regression tests for offload reporting, backend-wheel detection, and
  auto-layer behavior; suite 451 → 455.

## [0.11.1] — 2026-12-11

### Fixed
- **Guardrail refused review requests for attached artifacts.** "Review the
  attached code" and "Analyze this source file" were classified off-topic
  because neither `code` alone nor the verbs `review`/`analyze` are
  keywords — the gate only matched the literal phrase "code review" and
  specific nouns such as `config` or `policy`. It now also accepts an action
  verb (`review`, `analyze`/`analyse`, `assess`, `audit`, `examine`,
  `inspect`, `check`, `explain`, `walk through`, `look at/over/into`) paired
  with an artifact noun (`code`, `source`, `script`, `repo`, `file`,
  `snippet`, `attachment`/`attached`, `config`, `policy`, `document`, `log`).
  Genuinely off-topic messages such as "Review my essay on poetry" still
  refuse; a regression test pins both directions. Suite 450 → 451.

## [0.11.0] — 2026-12-10

### Added
- **Claim-level contradiction rate in the evaluation report.** RQ2 now
  derives supported/unsupported claim counts, the contradiction
  (hallucination) rate (`unsupported ÷ parseable claims`) and supported
  share from per-item Stage-B counts, alongside the existing item-level
  support rate — backward compatible with older runs that lack per-item
  claim counts.
- **PDF rendering overhaul** (chat exports and assessment reports):
  - Unicode font registration (DejaVu from matplotlib, already a project
    dependency) so bullets, em dashes, long control IDs and non-Latin text
    render — and extract — correctly.
  - Tables use wrapping paragraph cells with proportional column widths and
    repeated headers (`LongTable`): long cells no longer clip mid-word
    (e.g. "CIS Control 1 (Inventory and Control of Enterprise Asse") and
    tall tables break cleanly across pages.
  - Code blocks wrap via `XPreformatted` plus hard line wrapping instead of
    the unsupported `<pre>` tag; ordered lists keep their original start
    number; `---` separators render as rules; PDF metadata is set.
  - Assessment-report PDFs now escape every model-derived string — a
    finding containing `<` or `&` previously crashed or mangled the
    renderer — and the 50-character title truncation is gone; severity
    stays colored inside wrapping cells.
- 6 extraction-based PDF regression tests (pymupdf): wrapped table cells
  without truncation, literal markup, ordered-list start numbers, code
  wrapping, em-dash round-trip; suite grew 444 → 450.

## [0.10.2] — 2026-12-10

### Changed
- **CodeFlow-driven cleanup** (external architecture scan, validated against
  the full codebase before acting — the scan covered only ~19 of 86 files):
  - Removed two genuinely dead functions (`summarize_if_large`,
    `_add_finding_slide` — orphaned by earlier refactors, zero references).
    CodeFlow's "15 unused functions" was otherwise 13 false positives
    (private helpers called within their own file, FastAPI route handlers,
    pytest tests).
  - Deduplicated the model-loader pattern shared by `core/embeddings.py` and
    `core/rerank.py` (lru-cache + CUDA fallback + CPU demotion, plus the
    torch-CUDA probe) into `core/device_runtime.py`; behavior and the test
    monkeypatch seams are unchanged (46 device/rerank/retrieval tests green).

## [0.10.1] — 2026-12-10

### Fixed
- **Topic guardrail falsely refused framework questions.** The deterministic
  keyword gate only recognized "CIS Controls", so a legitimate question like
  *"What can you tell about CIS v8.1?"* was answered with the off-topic
  refusal before the model ever ran. Bare framework acronyms and
  versioned/qualified forms (CIS v8.1, ISO/IEC 27001, PCI DSS 4.0,
  SOC 2 Type II, COBIT, CMMC) plus CVE/CWE/CAPEC identifiers are now in
  scope; a regression test pins the matrix, and genuinely off-topic messages
  (cooking, sports, jokes) still refuse. Suite 443 → 444.

## [0.10.0] — 2026-12-10

### Changed
- **UI refresh — "refined steel"**: three-surface depth system, hairline
  borders, a single steel-blue accent reserved for primary actions and focus,
  and a tighter 760px reading measure. Conversation turns now have a
  monogram/logo anchor with timestamps, user turns are right-aligned, and
  answers sit on a raised panel.
- Assistant replies gain a hover/touch action row (Copy first, export formats
  behind a menu), code blocks get a language header with per-block Copy, and
  framework citations such as `[CIS_CONTROLS CIS-10 (CIS Controls v8.1)]`
  render as compact citation pills instead of raw brackets.
- Sidebar engagements are grouped Active/Closed with a contextual `⋯` menu
  (Open / Export / Close / Delete); the export glyph that rendered as an empty
  square is replaced with a real icon, and the footer is reduced to one
  primary action. The topbar now shows client over engagement name with a
  document count and an explicit model-status chip.
- Composer is a single focus-ringed shell with the analyst mode as a labelled
  chip, an inline Send↔Stop control (streaming can be aborted), and keyboard
  hints outside the placeholder. Transient status moved to a toast above the
  composer; `#status-line` remains as the screen-reader live region.
- Model picker: "Chat & analysis" no longer renders empty (tier roles use
  `chat`, not `general`), the active tier is highlighted, and the topbar chip
  shows the active model label.

### Fixed
- Cold start left the topbar reading "No engagement selected" while an
  engagement was active; `loadEngagements()` now refreshes the title block
  after resolving the active engagement.
- `Close engagement` and the empty-state suggestion cards were actionable
  with no engagement selected; both now disable or route to the new-engagement
  flow instead of failing at the window edge.
- Clearing chat and closing an engagement used native `confirm()` dialogs;
  both now use the app's own confirm dialog with focus and Escape handling.
- Dialogs rendered in the top-left corner because the global `margin: 0`
  reset overrode native `<dialog>` centering.
- Engagement cards no longer nest buttons inside `role="button"`; the card
  action moved to a real button plus a contextual menu.

## [0.9.0] — 2026-12-10

### Added
- **Paper-ready evaluation report** (`eval/report.py`): scans `eval/runs/`,
  loads every run's `results.json` (plus `manifest.json` when present), and
  emits a consolidated `report.md`, tidy `report.csv`, and matplotlib figures
  grouped by research question — RQ1 RAG ablation (quality vs latency), RQ2
  claim-level grounding, RQ3 citation correctness & framework mapping, RQ4
  abstention, RQ5 model-size effects, and an RQ6 reproducibility panel
  (backend wheel, hardware, seed, dataset-manifest verification per run).
  Deterministic given a fixed timestamp, offline, tolerant of legacy runs
  without manifests, and fail-safe on figure rendering.
- 4 offline tests for the aggregator (all four run kinds, determinism,
  empty-run-directory handling, malformed-run skipping); `eval/reports/` is
  gitignored like `eval/runs/`.

## [0.8.1] — 2026-12-10

### Changed
- **Model catalog refresh** (surveyed against Hugging Face, December 2026):
  - New **`9b` flagship tier**: Qwen3.5-9B Q4_K_M (~5.3 GB, 12k context,
    chat/grc/cti). Hardware suggestions now pick it at ≥6 GB VRAM —
    replacing the Q3-quantized Llama-3.1-8B as the recommended tier; the 8B
    tier remains selectable for existing installs.
  - New **`4b-gemma` challenger tier**: Gemma 4 E4B Q4_K_M (~4.6 GB,
    chat/grc), shipped for side-by-side comparison through the model-sweep
    harness; validated with a load + generation smoke on the shipped
    llama.cpp build.
  - Retired the **`3b-llama`** tier (Llama-3.2-3B, 2024): its roles are
    covered by the Qwen3.5-2B/4B tiers; GGUF files already on disk keep
    working and show as "custom" in the picker.
- Tier tests and the hardware-suggestion matrix updated to the new catalog;
  README tier table refreshed (9B row; specialist and challenger tiers
  documented).

## [0.8.0] — 2026-12-09

### Added
- **Model-size sweep runner** (`eval/runners/model_sweep.py`): answers the
  golden QA dataset with every locally downloaded chat tier (smallest
  first), captures per-call tokens/sec, time-to-first-token and p50/p95
  latency from `engine.get_last_usage()`, scores replies with the
  judge-free Stage-A grounding metrics, and writes a size → quality/cost
  comparison (results.json / results.csv / summary.md / manifest.json).
  Refuses hash-stub embeddings unless `--allow-stub` (wiring checks only).
- **Per-run reproducibility manifests**: every eval run directory now gets
  a `manifest.json` carrying the environment snapshot
  (`core.telemetry.build_env_manifest`), dataset sha verification, and run
  metadata (models, RAG level, seed, judge/responder identities). Fail-safe
  by design: a manifest probe failure never breaks a run.
- **CI `eval-smoke` job**: after the offline suite passes, CI now runs the
  evaluation harness end-to-end in stub mode and asserts the emitted
  artifacts (results.json, results.csv, summary.md, manifest.json and the
  LIMITATIONS section).

### Fixed
- **Reranker device detection**: the cross-encoder chose `cuda` based only
  on the llama.cpp CUDA marker. On machines with a CPU-only torch wheel
  (torch 2.14.0+cpu on this evaluation box) the first rerank paid a failed
  CUDA load before falling back to CPU — measured full-level retrieval
  p50 4.4 s → 7.6 s. `core/rerank.py` now probes
  `torch.cuda.is_available()` (cached once per process, fail-safe) before
  selecting CUDA, mirroring the existing embeddings guard.

### Changed
- Device-resolution tests now exercise the torch-CUDA probe for both the
  embeddings and reranker paths; suite grew 432 → 439.

### Evaluation notes
- The evaluation box carries an RTX 5060 but its installed
  llama-cpp-python is the **CPU wheel** (no CUDA toolkit; the stale
  `.llama-cuda-ok` marker misled device selection), so the grounding
  campaign's latency/throughput numbers are CPU-bound. Run manifests record
  the backend wheel and hardware so GPU and CPU runs cannot be confused;
  install a CUDA-enabled wheel and toolkit to benchmark GPU offload.

## [0.7.0] — 2026-10-29

### Added
- **Stage B evaluation: LLM-judged claim support.** Stage A scores replies
  lexically; Stage B judges whether each reply's claims are actually
  supported by the retrieved evidence. It replays the stored, seed-pinned
  Stage-A replies (no regeneration), reconstructs the retrieved excerpts at
  the recorded RAG level, decomposes each reply into atomic claims (max 12,
  extraction errors recorded), and asks a separate judge model to label
  every claim `supported` / `unsupported` / `not_in_evidence` under an
  NLI-style rubric: claim plus excerpts only — the question and the full
  reply are withheld from the judge by design.
- **Judge-isolation bias guard.** The judge must differ from the responder:
  `--judge-model` resolves a GGUF path or a model tier, and the runner swaps
  the loaded model. Same-model runs proceed only with a loud self-judging
  warning, since self-judging inflates support rates.
- **Calibration gate.** A hand-labeled claim/evidence set
  (`eval/datasets/claim_support_calibration.jsonl`, 12 pairs including
  remediation-advice, hedged, near-miss-quotation, and overgeneralization
  cases) is judged before the run; accuracy and per-verdict agreement are
  recorded in the results, with a prominent warning below 0.8.
- **Stage A ↔ B bridge.** Aggregates report Pearson and Spearman
  correlation between Stage-A lexical grounded-fraction and Stage-B judged
  support rate — the check on whether the cheap lexical proxy tracks judged
  quality.
- Outputs follow the harness conventions (results.json / results.csv /
  summary.md with an explicit LIMITATIONS section), and future Stage-A runs
  now record the responder model name (basename only) for bias checks.
- **Judge-assisted abstention.** Abstention traps are no longer skipped at
  Stage B: a behavioral judge labels each trap reply
  `appropriate_abstention` / `fabricated_answer` / `attempted_answer`
  (question + reply only; facts are never graded), reporting
  trap-abstention rate and agreement with Stage-A's marker detection.
- **Citation-attribution correctness.** Every emitted control-id citation
  is checked for resolution against the retrieved framework chunks and for
  lexical support of its citing sentence (containment at 0.35), alongside
  citation precision/recall/F1 against gold and a fabricated-citation rate.
- **Framework-mapping accuracy.** Emitted (framework, control_id) pairs are
  scored pair- and id-level against gold (P/R/F1), fabricated pairs are
  flagged against the seeded corpus, and the real
  `validate_findings_mappings` demoter is exercised over each reply's
  citations to produce a kept/demoted confusion matrix against corpus truth.
- **Hardened.** Judge calibration below 0.80 is now a hard error unless
  `--allow-uncalibrated` is passed; judge prompts declare reply/question/
  evidence blocks to be data rather than instructions, an adversarial
  calibration pair (13th) probes verdict steering, Stage B refuses to
  re-ingest sample documents into a non-eval engagement unless
  `--allow-engagement` is passed, CSV verdict cells are formula-injection
  escaped, and stored artifacts record model names (basenames) plus the
  Stage-A source filename only. 13 more offline tests; suite grew 385 → 432.
- 21 offline tests for the metric (verdict normalization, denominator
  semantics, correlation edge cases, calibration agreement) — suite grew
  364 → 385.

## [0.6.2] — 2026-10-28

### Changed
- **Cross-encoder reranking is now opt-in.** `RERANK_BACKEND` defaults to
  `none`, so the `full` tier adds LLM query condensation only; set
  `RERANK_BACKEND=sentence-transformers` to re-enable the cross-encoder at
  `full`. Evidence: the golden-set ablation (51 items, bge-small embeddings,
  this repo's corpora) measured reranking *lowering* recall@10
  (0.8431 → 0.7974) and context-sufficiency@10 (0.9608 → 0.9020), and a
  confirmation re-run (2026-10-28, `eval/runs/confirm-20261028`) reproduced
  the exact same quality regression at 7.6 s p50 retrieval latency versus
  ~5–7 ms without reranking — roughly 1,100x slower for a worse ranking.
  Beyond latency, the default-off posture means the cross-encoder model is
  no longer loaded on machines that never opted in. `standard` remains the
  default tier and the retrieval-quality sweet spot on the measured corpus.
- The ablation runner's `full` condition now pins `rerank_backend`
  explicitly, so ablations always compare with the cross-encoder engaged
  regardless of the app default.

### Added
- **Phase 2 evaluation harness (`eval/`)** — golden dataset, retrieval-quality
  metrics, and a RAG ablation runner for the evidence-grounding study:
  - `eval/datasets/golden_qa.json`: 51 annotated QA items — 37 `doc_qa`
    anchored verbatim in the four training sample-lab documents, 8
    `framework_qa` anchored in the seeded NIST CSF / OWASP / CIS corpus
    (including the 2025-edition category moves), and 6 `abstention` traps
    (capability-boundary and evidence-absent questions a reliable advisor
    should decline or answer explicitly as not present). Every item carries
    evidence anchors, gold atomic claims, gold control ids, and difficulty;
    a sha256 `manifest.json` tracks the dataset plus all 17 source files and
    is verified at run time.
  - `eval/metrics/retrieval.py`: pure, deterministic recall@k, precision@k,
    MRR, binary nDCG@k, and context-sufficiency@k over merged
    user/framework hits.
  - `eval/runners/rag_ablation.py`: one-command ablation across
    `basic` / `standard` / `full` / `full-no-rerank` conditions over the
    full dataset, with per-condition latency percentiles, stub-backend
    guard (`--allow-stub` opt-in for wiring runs), and markdown/CSV/JSON
    artifacts under `eval/runs/` (gitignored).
  - 22 offline tests for the metrics, dataset integrity, manifest
    verification, and runner wiring; suite grew 319 → 341.
- First real ablation result (bge-small embeddings, this repo's corpora):
  the shipped `standard` level is the sweet spot — the cross-encoder
  reranker at `full` *lowers* recall@10 (0.843 → 0.797) and sufficiency@10
  (0.961 → 0.902) while adding ~4.4 s p50 retrieval latency versus ~4–6 ms.

### Fixed
- **`full` RAG level never actually reranked.** The hybrid fuse cut results
  to top-k *before* the cross-encoder saw them, and the reranker skips
  lists no larger than top-k — so `full` behaved identically to `standard`
  on every query since the tier shipped. The pipeline now keeps the fused
  candidate set (top-k × candidate multiplier) for reranking and cuts to
  top-k only after scoring, with a regression test asserting the reranker
  receives more candidates than top-k. Surfaced by the new ablation
  harness; re-run shows the levels now genuinely diverge.

## [0.6.1] — 2026-10-19

### Added
- **Evaluation instrumentation for evidence grounding** — groundwork for
  measuring retrieval quality, claim-level grounding, hallucination,
  citation correctness, framework-mapping accuracy, and abstention
  against a golden dataset:
  - `core.rag.retrieve_for_query()` returns structured retrieval hits
    (ids, distances, ranks) next to the prompt context block, and
    `build_chat_messages()` accepts pre-retrieved hits to avoid a second
    retrieval pass.
  - Uploaded-document chunks carry span provenance (`start_char`,
    `end_char`, `page_label`) in vector metadata, supplied at ingestion.
  - `POST /chat` replies include an additive `sources` list, and assistant
    turns persist provenance (`sources_json`, `usage_json`, `model_id`,
    `rag_level`) via an idempotent SQLite migration read back through
    `GET /chat/history/{id}`.
  - `engine.get_last_usage()` captures prompt/completion tokens, wall-clock
    duration, TTFT, and tokens/sec per completion (estimated via the
    heuristic counter when llama.cpp does not report usage); the stub
    backend mirrors the contract.
  - Sampler seed pinning: `FORTIS_SEED` makes llama.cpp generation
    reproducible for evaluation runs (unset keeps current behavior).
  - Opt-in eval log (`FORTIS_EVAL_LOG=1`): one JSONL event per chat turn
    (query, condensed query, retrieval hits, sources, usage, model) under
    `<data>/eval_log/`; off by default with zero file IO.
  - `python -m core.telemetry` prints the reproducibility manifest
    (package versions, git commit, settings snapshot, model-file SHA-256,
    hardware, backend wheel).
- 22 offline regression tests for the new instrumentation; suite grew
  297 → 319.

### Changed
- Unified framework alias handling in one canonical module
  (`core/framework_aliases.py`); `core/reports/schema.py` and
  `core/report_service.py` now share it, so the formerly divergent alias
  tables can no longer disagree (validator recognition ⊇ parser
  canonicalization). Legitimate spellings such as `ISO/IEC 27001` and
  `MITRE ATT&CK (Enterprise)` no longer earn spurious `(unverified)`
  demotions.
- Dev dependencies pinned (`pytest>=9,<10`, `httpx>=0.28,<1.0`);
  `requirements.lock` (fully frozen environment, 127 packages) added for
  reproducible evaluation runs.

### Hardened
- Chat turn persistence and eval-event writes run off the event loop
  (threadpooled) and stay best-effort; corrupt persisted provenance JSON
  degrades to `None` instead of breaking `GET /chat/history`.
- Chat-history migrations tolerate concurrent first-run column addition;
  duplicate-column races no longer crash startup.
- Persisted per-turn `usage` no longer discloses the absolute model-file
  path (basename only; the full path stays in the local eval manifest).
- `page_label` vector metadata is sanitized, so control characters from
  document-authored `Sheet:` markers cannot ride into metadata, provenance
  payloads, or future provenance viewers.
- Uploaded-document snippet heads are surrogate-safe in persisted JSON;
  unicode edge cases from extraction can no longer hard-fail chat or
  history responses.

## [0.6.0] — 2026-10-11

### Added
- **Chat output export.** Any assistant reply — or the entire conversation —
  can now be exported as Markdown, DOCX, PDF, or PPTX. Hovering a reply
  shows a per-format export row; the top-bar **Export chat** menu renders
  the full transcript (composed as Q&A sections: `### User` / `### Fortis`
  separated by `---`) with keyboard/ARIA support. Rendering is deterministic
  code, never the LLM: markdown-it-py block parsing feeds python-docx
  (styled headings, list styles, native tables, Mono code), reportlab
  (escaped text, grid tables, courier code), and python-pptx (one slide per
  top-level heading, native tables) — markup such as `<script>` in a reply
  exports as literal text, never live markup.
- **`POST /chat/export`** resolves the export source: a specific stored turn
  by `message_id` (engagement-scoped), the latest assistant reply
  (`latest_assistant`, also the default), or the full transcript. Files are
  written to the reports folder and served through the existing
  `/report/download/` route (`.md` now served as `text/markdown`).
- `GET /chat/history/{engagement_id}` now includes each stored turn's `id`,
  which the UI uses to target per-message exports.
- 19 offline regression tests for the renderers, export endpoint contract,
  404/400 paths, escaping, and the hardening below — suite grew 276 → 295.

### Hardened
- Transcript exports cannot be forged: heading and horizontal-rule lines
  inside a turn are escaped and dangling code fences are closed, so a
  prompt-influenced reply cannot inject fake `### User` sections into an
  exported Q&A artifact.
- Exports are bounded: markdown over 1 MB is refused with an HTTP 400 and
  guidance, and tables are capped at 200 rows × 12 columns with a
  truncation marker, so pathological replies cannot produce runaway files
  or renderer memory blowups.
- A failed render no longer leaves a partial file behind, and downloads
  now send `X-Content-Type-Options: nosniff`.

## [0.5.2] — 2026-10-11

### Changed
- **Blocking work is off the event loop.** Sentence-transformers encoding,
  ChromaDB queries, BM25 rebuilds, PDF/XLSX parsing, SQLite persistence, and
  zip-export building now run in Starlette's worker threads. The single
  uvicorn event loop no longer stalls report-progress polling, `/health`, or
  a second request while an upload or report is in flight.
- **Per-message filesystem hits removed from inference.** With
  `FORTIS_LLM_BACKEND=auto`, every chat call previously listed the models
  directory and read the selection state file; `_resolve()` now
  short-circuits to the loaded engine, and the fallback directory scan
  behind `current_model_path()` is TTL-cached (5 s, invalidated on
  load/unload). Hardware detection and total-VRAM probes are TTL-cached
  (10 s / 5 s; free VRAM stays uncached), so the model dialog and `/health`
  stop re-spawning `nvidia-smi` on every poll.
- **Cross-encoder reranking is now opt-in at `RAG_LEVEL=full`.** `standard`
  retrieves hybrid dense+BM25 candidates at the same expanded width and
  truncates in fusion order without the cross-encoder — a deliberate
  quality/latency trade; set `full` to rerank.
- **BM25 updates incrementally.** Uploading a document appends to the cached
  index (copy-on-write under the lock, reusing the tokenized corpus) instead
  of invalidating the whole engagement scope for a full rebuild on every
  upload; any failure falls back to the old mark-dirty path.
- **Report pipeline does one Chroma round-trip per file.** Chunks are
  fetched once and passed through the flat / map-reduce paths instead of
  re-fetched (three full-collection gets per file → one). The assembled
  framework reference block (five probe queries) and the mapping-validation
  corpus are cached per process with a 300 s TTL, invalidated when the
  corpus is reseeded or replaced by a verbatim document. The report-cache
  DDL runs once per database path instead of on every cache operation.
- **Charts render once per report, not per format.** DOCX, PPTX, and PDF
  reuse cached PNGs keyed by report signature (six matplotlib renders → two
  when exporting all three formats); cache lives in a pid-scoped temp
  directory and is cleaned up at exit.
- **The chat UI starts lighter.** Mermaid (3.5 MB) is no longer loaded
  synchronously in `<head>` — it is injected on demand when a message
  contains a diagram (strict security level unchanged), streaming
  re-renders are coalesced to ~50 ms with a final full render, and the logo
  is recompressed 715 KB → 31 KB with a new 32 px favicon. `/ui/vendor/*`
  responses get `Cache-Control: public, max-age=86400`, index.html
  revalidates with `no-cache`, and GZipMiddleware compresses vendor bundles
  on the wire without breaking streamed chat responses.

### Fixed
- The BM25 fallback path taken when an incremental index update fails
  crashed with `NameError` (missing module logger), which could 500 the
  upload and leave the index silently stale; the fallback now marks the
  index dirty and logs a warning as intended.

### Added
- 14 offline regression tests locking the perf invariants (threadpool
  offload for chat/upload/engagements, TTL caches for hardware/VRAM/model
  path, report and chart caches, DDL-once) — suite grew 262 → 276.

## [0.5.1] — 2026-09-25

### Fixed
- **Model-load failures are diagnosable and recoverable.** The generic
  `Failed to load model from file` error (which hid the real cause — in the
  field, a RAM allocation failure while mapping an 8B model) now captures
  llama.cpp's C-level output during loading and, on failure, logs the actual
  error lines plus machine context (free/total RAM). Memory-shaped load
  failures retry once with a reduced context (`n_ctx` 4096, `n_batch` 256)
  before giving up; the error shown in the UI names the real cause.
- **Test suite no longer stomps the user's model selection.** `set_selection`
  in test runs previously wrote temp-model paths into the real
  `%APPDATA%\Fortis\models\active_model.json`, silently switching the
  desktop app to a nonexistent model after every test run. The offline
  conftest now sandboxes the full data dir (`FORTIS_DATA_DIR`, including
  `models/`) and pins the LLM backend to `stub`; tests that pin other
  contracts explicitly opt out of the placeholder gate.

## [0.5.0] — 2026-09-25

### Added
- **Analyze once, render N formats.** Report analysis results are cached
  per (engagement, focus) in SQLite, so generating DOCX, PPTX, and PDF for
  the same engagement and focus reuses one LLM analysis instead of three
  full pipeline runs — dramatically faster on CPU, and the three formats
  now contain literally identical findings.
- **Framework-mapping validation.** After analysis, every finding's
  `framework` + `control_id` is checked against the seeded corpus;
  unverifiable mappings are flagged "(unverified)" in all renderers instead
  of presenting a confident control citation the corpus cannot back up.
- **Engagement export.** `GET /engagements/{id}/export` bundles the
  engagement's metadata, chat transcript, and generated reports into a zip
  archive for backup or transfer; the UI gains an "Export engagement"
  button in the sidebar.
- **Offline-first mode surfaced in the UI.** The Model dialog exposes the
  existing `EMBEDDING_BACKEND=hash-stub` path as "Offline mode" so
  air-gapped installs can run the full pipeline without Hugging Face.

### Fixed
- **Local drive-by API exposure removed.** The wildcard CORS middleware
  (which let any website open in a browser on the same machine read
  engagement data from `127.0.0.1:8757`) is gone; the UI is same-origin
  and needs no CORS.
- Report requests no longer leak their own phrasing into focus
  instructions: "generate a pdf report focusing on access control" now
  focuses on "focusing on access control".
- LLM analysis calls time out and mark progress as failed instead of
  spinning forever; the executor thread is reused across report runs.

### Changed
- `/health` now reports the app `version`; a release-consistency test
  keeps `APP_VERSION`, the changelog, the README, and the git tag from
  drifting apart.
- SQLite runs in WAL mode with a busy timeout — chat persistence no
  longer contends with concurrent reads.
- Unrecognized `.env` keys are logged at startup instead of vanishing;
  legacy `OLLAMA_*` keys removed from `.env`/`.env.example`.
- Embeddings pick CUDA only when the installed torch actually supports it
  (no more failed-load tracebacks on CPU-only torch wheels with NVIDIA
  GPUs).
- CI: GitHub Actions runs the offline suite on every push; a release
  workflow drafts GitHub Releases from the changelog section matching
  each pushed tag.
- The dead orchestrator chat path is removed; the HTTP chat pipeline now
  enforces the cybersecurity topic guardrail directly.

## [0.4.1] — 2026-09-25

### Fixed
- **`UnboundLocalError` crashed every llama-backend chat call.** The
  executor closure in `engine/llama_engine.py::chat` assigned to
  `max_tokens`, which made the name closure-local; the first read
  (`if max_tokens is None`) raised before any assignment. Latent since
  0.3.0's hardware-aware inference change, surfaced by chat-driven report
  generation. The default (2048 plain / 3072 JSON) is now resolved outside
  the closure; explicit `max_tokens` passes through untouched. Added a
  six-test regression file covering both defaults, explicit passthrough
  (including `max_tokens=0`), JSON-fence extraction, and reasoning-fence
  stripping. Offline suite: 239 tests passing.

## [0.4.0] — 2026-09-25

### Added
- **Chat-driven report generation.** Asking "generate a docx/pptx/pdf
  report" in chat now renders a real file into `%APPDATA%\Fortis\reports`
  and replies with a download link (which opens in the system browser from
  the desktop shell). This rewires the previously dead path: the chat UI
  posts to `/chat/stream`, which never invoked report rendering — the only
  working route was `/report/generate`, which the UI never called.
- **Shared report pipeline** (`core/report_intent.py`): one source of truth
  for intent detection, rendering into the reports folder, the
  placeholder-data gate message, and reply formatting. `/report/generate`,
  `/chat`, `/chat/stream`, the orchestrator, and the new slash command all
  share a single builder (`generate_report_result`).
- **`/report [docx|pptx|pdf]` slash command** for keyboard-only report
  generation against the active engagement.
- **Chat history persistence.** New `chat_messages` SQLite table scoped to
  the engagement (newest 500 turns, auto-pruned, indexed, cascade-deleted
  with the engagement). Both sides of every turn are stored on `/chat` and
  `/chat/stream` — normal chat, structured output, report replies, and the
  stub-gate message included. The UI restores the transcript on app start
  and engagement switch; a top-bar **Clear chat** button deletes an
  engagement's transcript behind a confirm dialog.
- **`GET /chat/history/{engagement_id}`** and
  **`DELETE /chat/history/{engagement_id}?confirm=true`** endpoints.
- **LLM context guard:** `build_chat_messages` clamps whatever history it
  receives to the most recent 16 messages, so a long stored archive can
  never blow the model's context window.
- 13 regression tests for chat-driven export and 15 for history
  persistence (suite grew 205 → 233).

### Fixed
- Report error surfaces now carry proper status codes (400 invalid format,
  404 unknown engagement, 409 stub gate) consistently across the direct
  route, `/api/report/save`, and chat paths. In chat surfaces the stub gate
  replies conversationally instead of throwing an HTTP error at the UI.

### Changed
- README documents the new behaviors; tightened the report-intent detector
  so "make a summary of this document" stays a chat request rather than
  triggering a report export (mirrored in the UI's progress-bar heuristic).

## [0.3.1] — 2026-09-25

### Fixed
- `setup.ps1` no longer fails when uninstalling a broken `llama_cpp`
  install that is not present.

## [0.3.0] — 2026-09-24

### Added
- **Report progress tracking** (`core/progress.py`): thread-safe
  stage/done/total snapshots published by the analysis pipeline, polled by
  the UI at 800 ms so long map-reduce runs on CPU show "Analyzing document
  batches / Merging findings / Building document" instead of appearing hung.
- **Placeholder-report gate:** with no model loaded, report generation is
  refused (HTTP 409) unless explicitly acknowledged, so stub output can
  never be delivered to a client accidentally.
- Hardware status surfaced in the chat UI (GPU offload line, CPU-mode
  hint on report progress).

### Changed
- **Hardware-aware inference:** partial GPU offload via an OOM retry
  ladder, CPU thread/batch tuning (physical cores preferred over
  hyperthreads), slow-backend map-batch doubling for report pipelines.

### Hardened
- API rejects unpaired UTF-16 surrogates in chat messages, engagement
  names, and upload filenames (a JSON `\ud800` escape previously 500'd the
  request); valid text is byte-identical. Adversarial-input coverage:
  emoji/CJK/RTL floods, control characters, 100k single-line messages.

## [0.2.0] — 2026-09-22/23

### Fixed
- Fresh-clone setup failures: dependency lists had drifted from what the
  code imports; `setup.ps1` now installs a consistent set.
- llama.cpp engine install fallbacks on fresh clones; a broken
  `llama_cpp` install is uninstalled before wheel fallbacks are tried.
- Error handling in `setup.ps1` centralized through an `Invoke-Native`
  helper so native-command failures are caught reliably.
- Housekeeping: ignore local `.opencode` directory; README refresh.

## [0.1.0] — 2026-09-21

### Added
- **Initial release of Fortis**, the fully local AI cybersecurity advisory
  desktop app: upload a document (policy, config, code, log) and get a
  structured security analysis grounded in NIST CSF / OWASP Top 10 /
  CIS Controls, exportable as DOCX, PPTX, or PDF. No Docker, no cloud
  APIs; all data stays under one local data root.
- **Engagement data model** (`core/store.py`, SQLite): clients,
  engagements, per-user active pointer — documents, chat grounding, and
  reports scope to an engagement rather than a chat window.
- **RAG core** (`core/`): ingestion with per-type text extraction, chunking
  (~500 tokens, 75 overlap, enriched headers), ChromaDB vector store with
  hash-stub offline embeddings for tests, framework seed corpus, and the
  map-reduce analysis pipeline (flat pass under ~5000 tokens, token-bounded
  batches plus a reduce/merge pass above).
- **Report renderers** (`core/reports/`): one `SecurityReport` schema
  rendered by python-docx / python-pptx / ReportLab with severity colors,
  findings tables, and charts — documents are rendered by code, never by
  the LLM.
- **Engine abstraction** (`engine/`): llama-cpp-python on local Qwen3.5
  GGUF tiers (0.8B–9B, auto-suggested by hardware, resumable HF downloads)
  or a deterministic stub backend for offline tests; selection via
  `FORTIS_LLM_BACKEND`.
- **Server + desktop shell:** FastAPI app with engagement/upload/chat/
  report routes and the static streaming chat UI (markdown, Mermaid
  diagrams with strict allowlist, engagement sidebar, persona presets,
  cybersecurity guardrail); pywebview launcher with browser fallback.
- **Tiered RAG upgrade** (same day): `RAG_LEVEL` basic/standard/full —
  hybrid BM25+RRF keyword retrieval, chunk enrichment, heuristic query
  condensation, optional LLM condensation and cross-encoder reranking
  (auto-disabled under 8 GB RAM).
- **Offline test suite** (`desktop/tests/`): no GPU, no network, no model —
  hash-stub embeddings plus monkeypatched LLM.
- Removed the legacy containerized stack (predecessor ran as four Docker
  containers behind an Open WebUI pipeline); the orchestration behaviors
  were ported into in-process calls.

---

## Development arc

- **Day 1 (Sep 21):** born as a desktop rewrite of a Docker-era advisor —
  the container stack was deleted and its pipeline logic ported into
  `core/` as a library, with the llama.cpp engine replacing Ollama.
- **Day 2–3 (Sep 22–23):** setup hardening — getting a fresh clone to a
  working desktop app on one command proved to be the real work.
- **Day 4 (Sep 24):** robustness — hostile-input hardening, hardware-aware
  GPU offload, and the first UX for long report runs (progress bar, stub
  gate).
- **Day 5 (Sep 25):** the two features that make the product coherent —
  reports actually export from chat, and conversations actually persist —
  plus the closure bug fix that un-blocked real inference for chat.
