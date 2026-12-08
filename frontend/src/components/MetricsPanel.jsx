const pct = (x) => (x == null ? "–" : `${(100 * x).toFixed(1)}%`);
const num = (x, d = 3) => (x == null ? "–" : Number(x).toFixed(d));

const MODEL_LABELS = {
  popularity: "Popularity",
  content_baseline: "Content baseline",
  two_tower: "Two-tower",
  "two_tower+lightgcn": "+ LightGCN",
  cinesense_hybrid: "CineSense hybrid",
};

// Offline evaluation results (from GET /metrics) plus live serving stats.
export default function MetricsPanel({ metrics }) {
  if (!metrics) return <div className="panel"><h3>Metrics</h3><p className="muted">loading…</p></div>;
  const off = metrics.offline || {};
  const live = metrics.live || {};
  const ndcg = off["ndcg@10"] || {};
  const best = Math.max(...Object.values(ndcg).filter((v) => v != null), 0.0001);

  return (
    <div className="panel">
      <h3>Offline evaluation</h3>
      <div className="bars">
        {Object.entries(MODEL_LABELS).filter(([k]) => ndcg[k] != null).map(([k, label]) => (
          <div key={k} className="bar-row">
            <span>{label}</span>
            <div className="bar"><div style={{ width: `${(100 * ndcg[k]) / best}%` }} /></div>
            <b>{num(ndcg[k])}</b>
          </div>
        ))}
      </div>
      <p className="muted small">NDCG@10 on the chronological test split</p>
      <dl className="stats">
        <dt>NDCG@10 vs two-tower</dt><dd>{off["ndcg@10_lift_vs_two_tower"] == null ? "–" : `+${pct(off["ndcg@10_lift_vs_two_tower"])}`}</dd>
        <dt>Cold-start RMSE ↓</dt><dd>{pct(off.cold_start_rmse?.reduction)}</dd>
        <dt>HNSW p95 latency ↓</dt><dd>{pct(off.retrieval_latency?.p95_reduction)}</dd>
        <dt>HNSW recall@10</dt><dd>{pct(off.retrieval_latency?.["hnsw_recall@10"])}</dd>
        <dt>Load test</dt>
        <dd>{off.load_test?.concurrency ? `${off.load_test.concurrency.toLocaleString()} conc · ${pct(off.load_test.error_rate)} errors` : "–"}</dd>
      </dl>
      <h3>Live (this API worker)</h3>
      <dl className="stats">
        <dt>Requests</dt><dd>{live.requests ?? 0}</dd>
        <dt>Cache hit ratio</dt><dd>{pct(live.cache_hit_ratio)}</dd>
        <dt>p50 / p95</dt><dd>{num(live.p50_ms, 1)} / {num(live.p95_ms, 1)} ms</dd>
        <dt>LLM calls / failures</dt><dd>{metrics.explainer?.llm_calls ?? 0} / {metrics.explainer?.llm_failures ?? 0}</dd>
      </dl>
    </div>
  );
}
