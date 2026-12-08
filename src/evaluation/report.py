"""
Collect every JSON report in ``artifacts/reports`` into
``docs/evaluation_report.md`` and ``artifacts/serving/metrics.json`` (served
by ``GET /metrics`` and shown in the dashboard).

Usage:
    python -m src.evaluation.report
"""

from __future__ import annotations

import datetime as dt

from src.config import DOCS_DIR, HOME_DIR, REPORTS_DIR, ROOT_DIR, SERVING_DIR
from src.utils import get_logger, load_json, save_json

logger = get_logger(__name__)


def _pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _f(x, nd=4) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def summarize() -> dict:
    off = load_json(REPORTS_DIR / "offline_eval.json", {})
    cold = load_json(REPORTS_DIR / "cold_start.json", {})
    lat = load_json(REPORTS_DIR / "latency.json", {})
    load = load_json(REPORTS_DIR / "load_test.json", {})
    models = off.get("models", {})
    ndcg = {k: v.get("ndcg@10") for k, v in models.items()}
    tt, full = ndcg.get("two_tower"), ndcg.get("cinesense_hybrid")
    return {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "ndcg@10": ndcg,
        # Headline lift: the full hybrid (two-tower + LightGCN re-ranker) over two-tower retrieval alone.
        "ndcg@10_lift_vs_two_tower": (full / tt - 1) if tt and full is not None else None,
        "ndcg@10_lift_vs_content": off.get("ndcg@10_lift_vs_content"),
        "cold_start_rmse": {"cf": cold.get("cf", {}).get("rmse_cold"), "multimodal": cold.get("hybrid", {}).get("rmse_cold"),
                            "reduction": cold.get("cold_rmse_reduction")},
        "retrieval_latency": {"brute_force_p95_ms": lat.get("brute_force", {}).get("p95_ms"),
                              "hnsw_p95_ms": lat.get("hnsw", {}).get("p95_ms"),
                              "p95_reduction": lat.get("p95_latency_reduction"),
                              "hnsw_recall@10": lat.get("hnsw", {}).get("recall@10"),
                              "n_items": lat.get("n_items")},
        "load_test": {"concurrency": load.get("concurrency"), "throughput_rps": load.get("throughput_rps"),
                      "p95_ms": load.get("latency", {}).get("p95_ms"), "error_rate": load.get("error_rate")},
    }


def render_markdown(s: dict) -> str:
    off = load_json(REPORTS_DIR / "offline_eval.json", {})
    cold = load_json(REPORTS_DIR / "cold_start.json", {})
    lat = load_json(REPORTS_DIR / "latency.json", {})
    load = load_json(REPORTS_DIR / "load_test.json", {})
    rk = load_json(REPORTS_DIR / "ranker.json", {})
    out = ["# CineSense evaluation report", "",
           f"_Generated {s['generated_at']} by `python -m src.evaluation.report` from `artifacts/reports/*.json`._", ""]

    out += ["## Headline numbers", "", "| Claim | Measured |", "|---|---|",
            f"| NDCG@10 lift, full hybrid vs. two-tower retrieval alone | {_pct(s['ndcg@10_lift_vs_two_tower'])} |",
            f"| Cold-start RMSE reduction (items < {cold.get('threshold', 10)} train ratings) | {_pct(s['cold_start_rmse']['reduction'])} |",
            f"| Retrieval p95 latency reduction, HNSW vs. brute force | {_pct(s['retrieval_latency']['p95_reduction'])} |",
            f"| HNSW recall@10 vs. exact search | {_pct(s['retrieval_latency']['hnsw_recall@10'])} |",
            f"| Items indexed | {s['retrieval_latency']['n_items'] or 'n/a'} |",
            f"| Concurrent connections sustained (error rate) | {s['load_test']['concurrency'] or 'n/a'} ({_pct(s['load_test']['error_rate'])}) |",
            ""]

    if off:
        out += ["## Ranking quality (test split)", "",
                f"{off['n_users']} sampled test users; relevance = {off['relevance']}; train+val history excluded.", "",
                "| Model | NDCG@10 | Recall@10 | HitRate@10 | MRR@10 | Coverage@10 | Diversity@10 |",
                "|---|---|---|---|---|---|---|"]
        for name, r in off["models"].items():
            out.append(f"| {name} | {_f(r['ndcg@10'])} | {_f(r['recall@10'])} | {_f(r['hit@10'])} | {_f(r['mrr@10'])} "
                       f"| {_f(r['coverage@10'], 3)} | {_f(r['diversity@10'], 3)} |")
        out.append("")
    if rk:
        out += ["### Ranker hold-out (validation lists, within the 200 candidates)", "",
                "| Scorer | NDCG@10 |", "|---|---|"]
        out += [f"| {k} | {_f(v)} |" for k, v in rk.get("holdout_ndcg@10", {}).items()]
        out.append("")
    if cold:
        out += ["## Cold-start rating prediction", "",
                f"{cold['n_test']} test ratings, {cold['n_cold']} on cold items, {cold['n_unseen']} on items never seen in training.", "",
                "| Model | RMSE (all) | RMSE (cold) | RMSE (unseen) |", "|---|---|---|---|"]
        for name, label in (("cf", "Collaborative-only MF"), ("hybrid", "MF + SBERT/CLIP multimodal")):
            r = cold.get(name, {})
            out.append(f"| {label} | {_f(r.get('rmse_all'))} | {_f(r.get('rmse_cold'))} | {_f(r.get('rmse_unseen'))} |")
        out.append("")
    if lat:
        out += ["## Retrieval latency (single query, single thread)", "",
                f"{lat['n_items']} items x {lat['dim']}-d, top-{lat['k']}, {lat['n_queries']} queries.", "",
                "| Method | p50 ms | p95 ms | p99 ms | recall@10 vs exact |", "|---|---|---|---|---|",
                f"| Brute-force cosine | {_f(lat['brute_force']['p50_ms'], 3)} | {_f(lat['brute_force']['p95_ms'], 3)} | {_f(lat['brute_force']['p99_ms'], 3)} | 100% |"]
        for ef, r in lat["hnsw_sweep"].items():
            out.append(f"| HNSW efSearch={ef} | {_f(r['p50_ms'], 3)} | {_f(r['p95_ms'], 3)} | {_f(r['p99_ms'], 3)} | {_pct(r['recall@10'])} |")
        out.append("")
    if load:
        l = load["latency"]
        out += ["## Load test", "",
                f"`{load['concurrency']}` concurrent connections, {load['requests']} requests, explain={load['explain']}.", "",
                "| Throughput (req/s) | p50 ms | p95 ms | p99 ms | Error rate | Cache hit ratio |", "|---|---|---|---|---|---|",
                f"| {load['throughput_rps']:.0f} | {_f(l.get('p50_ms'), 1)} | {_f(l.get('p95_ms'), 1)} | {_f(l.get('p99_ms'), 1)} "
                f"| {_pct(load['error_rate'])} | {_pct(load['cache_hit_ratio'])} |", ""]
    return "\n".join(out)


def main() -> dict:
    s = summarize()
    save_json(s, SERVING_DIR / "metrics.json")
    md = render_markdown(s)
    targets = [REPORTS_DIR / "evaluation_report.md"]
    if HOME_DIR == ROOT_DIR:  # only real runs update the committed docs, never synthetic/test runs
        targets.append(DOCS_DIR / "evaluation_report.md")
    for path in targets:
        path.write_text(md)
    logger.info("Wrote %s and %s", ", ".join(map(str, targets)), SERVING_DIR / "metrics.json")
    return s


if __name__ == "__main__":
    main()
