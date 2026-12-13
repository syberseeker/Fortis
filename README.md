<img width="410" height="153" alt="ChatGPT Image Sep 21, 2026, 07_58_18 AM" src="https://github.com/user-attachments/assets/8c417fd3-1622-4879-a2e4-f0bfe9040d3e" />



# Fortis
## Private AI Cybersecurity Advisor

Fortis is a fully local AI cybersecurity advisory desktop application for
security assessments, document reviews, configuration analysis, and consulting
workflows.

**Current version: 0.12.0** — see [CHANGELOG.md](CHANGELOG.md) for the full
development history. Stable releases are tagged `v0.1.0` … `v0.12.0`.

Upload policies, configurations, source code, logs, architecture documents,
or other security evidence and interact with a locally running AI advisor
grounded in frameworks such as NIST CSF, OWASP Top 10, and CIS Controls.

Fortis combines local LLM inference, retrieval-augmented generation, persistent
engagements, and structured reporting to turn security evidence into actionable
findings and consultant-style deliverables.

### What Fortis provides

- Fully local LLM inference using llama.cpp and GGUF models
- Hardware-aware model selection and GPU offloading
- Retrieval-Augmented Generation with Basic, Standard, and Full modes
- Persistent client and assessment engagements
- Document-grounded cybersecurity conversations
- Security analysis mapped to recognized frameworks
- Persistent chat history per engagement
- Chat reply and conversation export to Markdown, DOCX, PDF, and PPTX
- DOCX, PPTX, and PDF report generation
- Local vector storage and evidence management
- Windows, Linux, and macOS support
- No cloud AI APIs or telemetry

**Your documents, models, conversations, vector database, and reports remain
on your machine.**

## Quick start

```powershell
# Windows
powershell -ExecutionPolicy Bypass -File setup.ps1
```
```bash
# macOS / Linux
bash setup.sh
```

Then in the app: **⚙ Model** → pick a tier (a suggestion is pre-marked for
your hardware; the ~3.4 GB download happens once) → **+ New engagement** →
attach a document (📎) → chat.

## Model tiers (Qwen3.5, llama.cpp GGUF, auto-suggested by hardware)

| Tier | Size | Runs on |
|---|---|---|
| 0.8B | ~1.0 GB | anything |
| 2B | ~2.7 GB | 8 GB RAM |
| 4B *(default)* | ~3.4 GB | 4 GB+ VRAM or 16 GB RAM |
| 9B | ~5.3 GB | 6 GB+ VRAM |

Specialist tiers for code review (Qwen2.5-Coder 1.5B/3B/7B) and OSINT/CTI
reasoning (DeepSeek-R1 Distill 7B) are available in the Model dialog, plus a
**Gemma 4 E4B** challenger tier (4.6 GB) for side-by-side comparison.

## GPU acceleration (optional)

Fortis runs on CPU out of the box. To use an NVIDIA GPU, install a CUDA build
of `llama-cpp-python` plus the CUDA runtime DLLs:

1. Install the **NVIDIA CUDA Toolkit** (12.8 or newer; Blackwell RTX 50-series
   needs 12.8+). On Windows the 64-bit runtime DLLs live in
   `<toolkit>\bin\x64` — add that folder to `PATH` (setup adds the user PATH
   entry when present).
2. Get a matching prebuilt wheel for your Python version. The community
   builds at `github.com/JamePeng/llama-cpp-python` ship current
   `cu128`/`cu132` `win_amd64` wheels (e.g.
   `llama_cpp_python-0.4.10+cu132-cp314-cp314-win_amd64.whl`).
3. Re-run setup pointing at the wheel:

   ```powershell
   $env:FORTIS_LLAMA_WHEEL_URL="https://github.com/.../llama_cpp_python-0.4.10+cu132-cp314-cp314-win_amd64.whl"
   powershell -ExecutionPolicy Bypass -File setup.ps1
   ```

   Setup verifies that the wheel actually reports GPU offload before writing
   `.llama-cuda-ok`; a wheel that cannot offload falls back to the standard
   CUDA/CPU wheels automatically.
4. Restart Fortis. The Model dialog shows "GPU: all layers offloaded (CUDA)"
   when offload is active, and an honest CPU warning otherwise.

```bash
# macOS / Linux: install the CUDA wheel with pip, then run setup as usual
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124
bash setup.sh
```

## RAG modes

Retrieval quality is tiered via `RAG_LEVEL` (see `.env.example`):

- **basic** — dense embeddings only (the original behavior).
- **standard** *(default)* — adds hybrid BM25+RRF keyword retrieval, chunk
  enrichment headers, and heuristic query condensation. Pure Python, no
  model — runs on any hardware.
- **full** — adds LLM query condensation. Cross-encoder reranking is now
  opt-in (`RERANK_BACKEND=sentence-transformers`): the golden-set ablation
  measured it lowering recall@10 (0.843 → 0.797) while adding ~4.4 s p50
  retrieval latency, so it ships off by default.

## Architecture

```
┌──────────────────────────────────────────────┐
│ desktop/app.py    pywebview native window    │
│   └── server/app.py   FastAPI (127.0.0.1)    │
│         ├── /api/*      UI: model mgmt, etc. │
│         ├── core routers: engagements,       │
│         │   upload, chat, report             │
│         └── server/static  chat UI           │
├──────────────────────────────────────────────┤
│ engine/  llama.cpp GGUF runtime              │
│          model tiers + download manager      │
│          hardware detection                  │
├──────────────────────────────────────────────┤
│ core/    ingestion · ChromaDB · embeddings   │
│          RAG + persona · map-reduce analysis │
│          DOCX/PPTX/PDF renderers · SQLite    │
│          (engagements + chat history)        │
└──────────────────────────────────────────────┘
```

- `core/` is the battle-tested RAG backend, reused as a library (same API,
  same report schema, same offline test suite - run with 'python -m pytest desktop/tests/'.
- `engine/` replaces Ollama with in-process llama.cpp; models are Qwen3.5
  Q4_K_M GGUFs pulled from Hugging Face with resume support.
- `server/` adds the UI-facing API (model picker, slash commands) and the
  chat interface (streaming, markdown tables, engagement sidebar, report
  generation from chat).

## Engagements

Documents, chat grounding, chat history, and reports are scoped to a
persistent **engagement** (a client + a piece of work). Create/switch/close
them with sidebar buttons or slash commands (`/new-engagement Client ::
Name`, `/engagements`, `/use <id>`, `/whoami`, `/close-engagement`,
`/report [docx|pptx|pdf]`).

Everything survives restarts — including the conversation: chat turns are
stored per engagement (newest 500) and restored automatically when you
reopen the app or switch back. **Clear chat** (top bar) deletes the saved
transcript for the active engagement; uploaded documents and reports are
kept. Asking for a report in chat ("generate a pdf report") generates the
real file into the reports folder and replies with a download link.

## Headless / server mode

```bash
python -m server.app --port 8757     # same UI at http://127.0.0.1:8757
```

## What this is / isn't

- IS: a document- and config-review advisor that maps findings to
  recognized frameworks and produces consultant-style deliverables.
- ISN'T: a malware sandbox, network scanner, or PCAP deep-inspection tool.
  The persona says so if asked.

Privacy: everything — models, documents, chat history, reports — stays in
`%APPDATA%\Fortis` (or `~/.local/share/Fortis`). Nothing is sent anywhere;
there are no telemetry or cloud calls.

## Version history

| Version | Date | Highlights |
|---|---|---|
| 0.12.0 | 2026-12-14 | RAG quick wins: prompt budgeting, tokenizer-accurate chunking, dedupe + exact-search fallback, scoped eval metrics, shorter answers, JSON grammar |
| 0.11.4 | 2026-12-11 | GPU acceleration path: `FORTIS_LLAMA_WHEEL_URL` wheel install, verified offload detection (CUDA 13.x + Blackwell) |
| 0.11.3 | 2026-12-11 | Eval harness isolation (own data store), canonical engagement ids on recreate, honest resume checkpoints |
| 0.11.2 | 2026-12-11 | Honest GPU/offload reporting (`llama_supports_gpu_offload` probe) + installers verify offload before marking CUDA |
| 0.11.1 | 2026-12-11 | Guardrail fix: review/analyse requests for attached artifacts (e.g. "Review the attached code") are in scope |
| 0.11.0 | 2026-12-10 | PDF rendering overhaul (wrapping tables, Unicode fonts, safe escaping) + claim-level contradiction rate in the eval report |
| 0.10.2 | 2026-12-10 | CodeFlow-driven cleanup: dead functions removed, embeddings/reranker loader pattern deduplicated into `core/device_runtime.py` |
| 0.10.1 | 2026-12-10 | Fix guardrail false refusals for framework shorthand (CIS v8.1, ISO/IEC 27001, PCI DSS 4.0, CVE/CWE/CMMC) |
| 0.10.0 | 2026-12-10 | Chat UI refresh: refined-steel theme, avatar/time turns, copy & stop actions, citation pills, engagement action menu, dialog and status fixes |
| 0.9.0 | 2026-12-10 | Paper-ready evaluation report (`eval/report.py`): per-RQ tables, CSV, figures, reproducibility panel |
| 0.8.1 | 2026-12-10 | Model catalog refresh: Qwen3.5-9B flagship tier, Gemma 4 E4B challenger, Llama-3.2-3B tier retired |
| 0.8.0 | 2026-12-09 | Model-size sweep runner, per-run manifests, CI eval-smoke job, reranker device fix (torch-CUDA probe) |
| 0.7.0 | 2026-10-29 | Stage B eval: LLM-judged claim support over stored replies, judge-isolation bias guard, calibration gate, Stage A↔B correlation |
| 0.6.2 | 2026-10-28 | Cross-encoder reranking becomes opt-in (golden-set ablation shows it lowers recall); `full` = LLM condensation tier |
| 0.6.1 | 2026-10-19 | Evidence-grounding instrumentation: retrieval provenance + sources payload, chunk span metadata, seed pinning, usage capture, unified framework aliases |
| 0.6.0 | 2026-10-11 | Chat replies and transcripts export to md/docx/pdf/pptx; hardened against forged transcripts and oversized exports |
| 0.5.2 | 2026-10-11 | Performance pass: non-blocking event loop, cached retrieval/report hot paths, incremental BM25, rerank opt-in at `full` |
| 0.5.1 | 2026-09-25 | Model-load failures show the real cause and retry with reduced context; tests no longer overwrite the model selection |
| 0.5.0 | 2026-09-25 | Analyze once / render N formats; framework-mapping validation; engagement export; CORS removed; CI |
| 0.4.1 | 2026-09-25 | Fix `UnboundLocalError` crash on every llama-backend chat call |
| 0.4.0 | 2026-09-25 | Reports export from chat; chat history persists per engagement; `/report` command; Clear chat |
| 0.3.0 | 2026-09-24 | Hardware-aware GPU offload; report progress bar; placeholder-report gate; input hardening |
| 0.2.0 | 2026-09-22/23 | Fresh-clone setup hardening, llama.cpp install fallbacks |
| 0.1.0 | 2026-09-21 | Initial release: RAG core, engagement store, report renderers, tiered RAG |

Details in [CHANGELOG.md](CHANGELOG.md).

## Repo layout

```
fortis/
├── setup.ps1 / setup.sh       # one-command setup + launch
├── core/                      # RAG backend (lib): ingestion, Chroma, RAG,
│   │                          # map-reduce analysis, report renderers,
│   │                          # report intent, engagement/chat store
│   ├── frameworks/            # NIST/OWASP/CIS/… seed corpus + PDF loader
│   └── reports/               # docx/pptx/pdf renderers + schema
├── engine/                    # llama.cpp runtime, GGUF tiers, hw detection
├── server/                    # FastAPI app, UI API, static chat UI
├── desktop/app.py             # pywebview launcher
├── desktop/tests/             # offline integration suite (no GPU/network)
├── training/                  # workshop guides + lab docs
├── eval/                        # offline eval harness (golden QA, retrieval ablation, grounding, claim support)
└── openwebui/                 # Open WebUI container (optional chat UI)
```
