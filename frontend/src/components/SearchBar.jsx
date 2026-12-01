import { useEffect, useState } from "react";
import { searchMovies } from "../api/client";

// User id / top-k / explain controls, plus a movie picker for cold-start users.
export default function SearchBar({ onSubmit, loading }) {
  const [userId, setUserId] = useState("");
  const [topK, setTopK] = useState(10);
  const [explain, setExplain] = useState(true);
  const [query, setQuery] = useState("");
  const [suggestions, setSuggestions] = useState([]);
  const [liked, setLiked] = useState([]);

  useEffect(() => {
    if (query.trim().length < 2) {
      setSuggestions([]);
      return undefined;
    }
    const t = setTimeout(() => searchMovies(query).then(setSuggestions).catch(() => setSuggestions([])), 250);
    return () => clearTimeout(t);
  }, [query]);

  const submit = (e) => {
    e.preventDefault();
    const body = { top_k: Number(topK), explain, liked_movie_ids: liked.map((m) => m.movie_id) };
    if (userId !== "") body.user_id = Number(userId);
    if (body.user_id == null && body.liked_movie_ids.length === 0) return;
    onSubmit(body);
  };

  const addLiked = (m) => {
    if (!liked.find((x) => x.movie_id === m.movie_id)) setLiked([...liked, m]);
    setQuery("");
    setSuggestions([]);
  };

  return (
    <form className="searchbar" onSubmit={submit}>
      <label>
        User id
        <input type="number" min="1" placeholder="e.g. 4213" value={userId} onChange={(e) => setUserId(e.target.value)} />
      </label>
      <label className="grow">
        …or movies you like
        <div className="picker">
          {liked.map((m) => (
            <span key={m.movie_id} className="chip" onClick={() => setLiked(liked.filter((x) => x !== m))}>
              {m.title} ✕
            </span>
          ))}
          <input placeholder="search titles" value={query} onChange={(e) => setQuery(e.target.value)} />
          {suggestions.length > 0 && (
            <ul className="suggestions">
              {suggestions.map((m) => (
                <li key={m.movie_id} onClick={() => addLiked(m)}>{m.title}</li>
              ))}
            </ul>
          )}
        </div>
      </label>
      <label>
        Top-k
        <select value={topK} onChange={(e) => setTopK(e.target.value)}>
          {[5, 10, 20].map((k) => <option key={k}>{k}</option>)}
        </select>
      </label>
      <label className="toggle">
        <input type="checkbox" checked={explain} onChange={(e) => setExplain(e.target.checked)} /> Explain
      </label>
      <button type="submit" disabled={loading}>{loading ? "Ranking…" : "Recommend"}</button>
    </form>
  );
}
