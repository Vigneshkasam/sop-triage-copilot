import json
import math
import tempfile
import time
from pathlib import Path

from fastembed import TextEmbedding
from qdrant_client import QdrantClient

from src.retrieval.indexer import COLLECTION_NAME, DENSE_MODEL_NAME, index_sops
from src.retrieval.searcher import _get_models, hybrid_search_sops

ROOT_DIR = Path(__file__).resolve().parents[1]
GOLDEN_PATH = ROOT_DIR / "eval" / "golden_cases.json"
OUTPUT_PATH = ROOT_DIR / "eval" / "ablation_results.json"


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, math.ceil((pct / 100.0) * len(ordered)) - 1)
    return ordered[idx]


def _dense_only_unfiltered(
    client: QdrantClient,
    dense_model: TextEmbedding,
    query: str,
    top_k: int = 4,
) -> list[dict]:
    """Baseline: dense semantic search only, no version filter, no Cross-Encoder."""
    dense_vec = next(dense_model.embed([query])).tolist()
    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=dense_vec,
        using="dense",
        limit=top_k,
        with_payload=True,
    )
    return [pt.payload for pt in response.points if pt.payload]


def _evaluate_mode(
    name: str,
    cases: list[dict],
    search_fn,
) -> dict:
    hits_at_1 = 0
    hits_at_4 = 0
    reciprocal_ranks: list[float] = []
    queries_with_deprecated_leak = 0
    total_deprecated_chunks = 0
    latencies_ms: list[float] = []
    missed_at_1: list[dict] = []

    for case in cases:
        t0 = time.perf_counter()
        results = search_fn(case["query"])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        leaked_here = 0
        for r in results:
            tag = f"{r['doc_id']}:{r['version']}"
            if not r.get("is_active", True) or tag in case.get("forbidden_versions", []):
                leaked_here += 1

        if leaked_here > 0:
            queries_with_deprecated_leak += 1
            total_deprecated_chunks += leaked_here

        rank_found = None
        for idx, r in enumerate(results, start=1):
            if r["doc_id"] == case["expected_doc_id"] and r["version"] == case["expected_version"]:
                rank_found = idx
                break

        if rank_found is not None:
            hits_at_4 += 1
            if rank_found == 1:
                hits_at_1 += 1
            else:
                missed_at_1.append(
                    {
                        "id": case["id"],
                        "expected": f"{case['expected_doc_id']} v{case['expected_version']}",
                        "got_rank_1": f"{results[0]['doc_id']} v{results[0]['version']}",
                        "found_at_rank": rank_found,
                    }
                )
            reciprocal_ranks.append(1.0 / rank_found)
        else:
            missed_at_1.append(
                {
                    "id": case["id"],
                    "expected": f"{case['expected_doc_id']} v{case['expected_version']}",
                    "got_rank_1": f"{results[0]['doc_id']} v{results[0]['version']}" if results else "none",
                    "found_at_rank": None,
                }
            )
            reciprocal_ranks.append(0.0)

    n = len(cases)
    return {
        "mode": name,
        "num_queries": n,
        "recall_at_1": round(hits_at_1 / n, 4),
        "recall_at_4": round(hits_at_4 / n, 4),
        "mrr": round(sum(reciprocal_ranks) / n, 4),
        "deprecated_leak_rate": round(queries_with_deprecated_leak / n, 4),
        "deprecated_leak_queries": queries_with_deprecated_leak,
        "deprecated_leak_chunks": total_deprecated_chunks,
        "p50_latency_ms": round(_percentile(latencies_ms, 50), 1),
        "p95_latency_ms": round(_percentile(latencies_ms, 95), 1),
        "missed_at_1": missed_at_1,
    }


def main() -> None:
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    cases = golden["retrieval_cases"]

    # Warm up local FastEmbed models once so cold-start load time does not skew latency
    dense_model, _, _ = _get_models()
    _ = next(dense_model.embed(["warmup query"]))

    with tempfile.TemporaryDirectory(prefix="sop_ablation_") as tmp_dir:
        client = QdrantClient(path=tmp_dir)
        try:
            indexed = index_sops(client=client)
            print(f"Indexed {indexed} SOP chunks into isolated benchmark Qdrant instance.\n")

            # Warm up hybrid pipeline once
            _ = hybrid_search_sops(client, "warmup refund query", top_k=4, only_active=True)

            baseline = _evaluate_mode(
                name="Baseline (Dense-Only, Unfiltered)",
                cases=cases,
                search_fn=lambda q: _dense_only_unfiltered(client, dense_model, q, top_k=4),
            )
            production = _evaluate_mode(
                name="Production (Hybrid RRF + Cross-Encoder + is_active)",
                cases=cases,
                search_fn=lambda q: hybrid_search_sops(client, q, top_k=4, only_active=True),
            )
        finally:
            client.close()

    report = {
        "dataset_size": len(cases),
        "baseline": baseline,
        "production": production,
    }
    OUTPUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Print README-ready Markdown table
    print("### Ablation Benchmark Results (30 Noisy SaaS Billing Queries, $0 API Cost)\n")
    print("| Metric | Baseline (Dense-Only, Unfiltered) | Production (Hybrid RRF + Rerank + Active Filter) |")
    print("| :--- | :---: | :---: |")
    print(f"| **Recall@1** | {baseline['recall_at_1']*100:.1f}% | **{production['recall_at_1']*100:.1f}%** |")
    print(f"| **Recall@4** | {baseline['recall_at_4']*100:.1f}% | **{production['recall_at_4']*100:.1f}%** |")
    print(f"| **MRR** | {baseline['mrr']:.3f} | **{production['mrr']:.3f}** |")
    print(
        f"| **Deprecated v1 Leak Rate** | {baseline['deprecated_leak_rate']*100:.1f}% "
        f"({baseline['deprecated_leak_queries']}/{baseline['num_queries']}) | "
        f"**{production['deprecated_leak_rate']*100:.1f}% ({production['deprecated_leak_queries']}/{production['num_queries']})** |"
    )
    print(f"| **p50 Latency (CPU)** | {baseline['p50_latency_ms']:.1f} ms | {production['p50_latency_ms']:.1f} ms |")
    print(f"| **p95 Latency (CPU)** | {baseline['p95_latency_ms']:.1f} ms | {production['p95_latency_ms']:.1f} ms |")

    if production["missed_at_1"]:
        print(f"\nProduction Rank-1 misses ({len(production['missed_at_1'])}):")
        for m in production["missed_at_1"]:
            print(f"  - {m['id']}: expected {m['expected']}, got {m['got_rank_1']} (found at rank {m['found_at_rank']})")

    print(f"\nSaved full JSON report to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()