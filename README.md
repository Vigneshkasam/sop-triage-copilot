# SOP-Grounded Support Ticket Triage Copilot

An operational AI triage system for **SaaS Billing Support** built with **version-filtered Hybrid RAG (Qdrant)**, a **read/write-separated MCP v2 server**, and a **durable LangGraph Human-in-the-Loop (HITL) approval gate**.

Instead of a free-form chatbot, the agent investigates billing tickets against active SOPs, drafts structured database mutations, pauses via `interrupt()` before any write-back, and logs every human decision to an immutable SQLite audit trail.

## Key Features

- **Pre-Retrieval Policy Filtering:** Enforces `is_active=True` inside Qdrant prefetch filters before RRF fusion and Cross-Encoder re-ranking, eliminating deprecated v1 policy leakage.
- **Durable HITL Approval Gate:** Pauses at a side-effect-free `approval_gate` node using LangGraph `interrupt()` and `AsyncSqliteSaver`; supports **Approve**, **Approve with Edits**, and **Reject** via `Command(resume=...)`.
- **Server-Side MCP Guardrails:** Separates read-only vs. mutating tools (2 read-only, 4 guarded write tools) and blocks refunds on pending holds, active chargebacks, non-refundable fees, and over-invoice amounts with `ToolError`.
- **Out-of-Scope Refusal:** Short-circuits non-billing queries scoring below `MIN_RERANK_SCORE (-2.0)` before LLM invocation.

## Tech Stack

- **Agent & Orchestration:** LangGraph (`StateGraph`, `AsyncSqliteSaver`, `interrupt()`), OpenAI Structured Outputs (`Pydantic`)
- **Hybrid RAG:** Qdrant (local), FastEmbed (`bge-small-en-v1.5`, `Qdrant/bm25`, `ms-marco-MiniLM-L-6-v2`)
- **Tools & Storage:** MCP Python SDK v2 (`MCPServer`), SQLite
- **API & UI:** FastAPI, Uvicorn, Streamlit
- **Testing:** `pytest`, `anyio` 

## Retrieval Ablation Benchmark 

Benchmarked via `python -m eval.benchmark_ablation` across **30 noisy billing queries** (`eval/golden_cases.json`):

| Metric | Dense-Only (Unfiltered) | Hybrid RRF + Rerank + `is_active` |
| :--- | :---: | :---: |
| **Recall@1** | 80.0% (24/30) | **90.0% (27/30)** |
| **Recall@4** | 96.7% (29/30) | **30/30** |
| **MRR** | 0.867 | **0.939** |
| **Deprecated v1 Leaks** | 43.3% (13/30) | **0% (0/30)** |
| **p95 Latency (CPU)** | 10.7 ms | 281.9 ms |

- **Trade-Off:** Local CPU Cross-Encoder re-ranking adds ~271 ms p95 (minor relative to 1–3s LLM synthesis) to gain +10 pp Recall@1 and eliminate deprecated policy citations.
- **Rank-1 Misses (3/30):** `RET-03`, `RET-08`, and `RET-11` ranked an adjacent SOP #1 due to keyword overlap (*downgrade/cancel*), with all 3 recovering the target SOP within Top-3 (`top_k=4`).

## Quickstart

### 1. Setup
```bash
git clone https://github.com/Vigneshkasam/sop-triage-copilot.git
cd sop-triage-copilot
python -m venv .venv

# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```
