import { useEffect, useState } from "react";
import { getHealth, getHistory, getMetrics, getRecommendations } from "./api/client";
import MetricsPanel from "./components/MetricsPanel";
import RecommendationCard from "./components/RecommendationCard";
import SearchBar from "./components/SearchBar";

export default function App() {
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [metrics, setMetrics] = useState(null);
  const [health, setHealth] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [lastQuery, setLastQuery] = useState(null);

  const refreshMetrics = () => getMetrics().then(setMetrics).catch(() => {});

  useEffect(() => {
    getHealth().then(setHealth).catch(() => setError("API not reachable - is the backend running on :8000?"));
    refreshMetrics();
  }, []);

  const run = async (query) => {
    setLoading(true);
    setError("");
    setLastQuery(query);
    try {
      const data = await getRecommendations(query);
      setResult(data);
      if (query.user_id != null && data.strategy === "hybrid") {
        getHistory(query.user_id).then(setHistory).catch(() => setHistory([]));
      } else {
        setHistory([]);
      }
      refreshMetrics();
    } catch (e) {
      setError(e.response?.data?.detail?.[0]?.msg || e.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app">
      <header className="header">
        <div>
          <h1>CineSense</h1>
          <p className="tagline">Two-tower retrieval · LightGCN re-ranking · SBERT + CLIP · LLM explanations</p>
        </div>
        {health && (
          <div className="health">
            <span className="dot" /> {health.n_items.toLocaleString()} movies · {health.n_users.toLocaleString()} users ·
            cache: {health.cache_backend} · LLM: {health.llm_enabled ? "on" : "template"}
          </div>
        )}
      </header>

      <SearchBar onSubmit={run} loading={loading} />
      {error && <div className="error">{error}</div>}

      <main className="layout">
        <section>
          {result && (
            <div className="result-meta">
              <span className="pill">{result.strategy}</span>
              <span className="pill">{result.latency_ms.toFixed(1)} ms</span>
              <span className="pill">{result.cached ? "cache hit" : "computed"}</span>
              <span className="pill">explanations: {result.explanation_source}</span>
            </div>
          )}
          <div className="grid">
            {result?.recommendations.map((m) => (
              <RecommendationCard key={m.movie_id} movie={m} userId={lastQuery?.user_id}
                                  onFeedback={() => lastQuery && run(lastQuery)} />
            ))}
          </div>
          {!result && !loading && (
            <div className="empty">Enter a MovieLens user id, or pick a few movies you like, to get recommendations.</div>
          )}
        </section>

        <aside>
          <MetricsPanel metrics={metrics} />
          {history.length > 0 && (
            <div className="panel">
              <h3>Recently rated by user {lastQuery?.user_id}</h3>
              <ul className="history">
                {history.map((h) => (
                  <li key={h.movie_id}><span>{h.title}</span><b>{h.rating.toFixed(1)}★</b></li>
                ))}
              </ul>
            </div>
          )}
        </aside>
      </main>
    </div>
  );
}
