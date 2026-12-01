import FeedbackButtons from "./FeedbackButtons";

const SIGNALS = [
  ["tt_score", "Two-tower"],
  ["gcn_score", "LightGCN"],
  ["content_sim", "Content"],
];

// One recommended movie: poster, metadata, LLM explanation, model signals, feedback.
export default function RecommendationCard({ movie, userId, onFeedback }) {
  return (
    <article className="card">
      <div className="poster">
        {movie.poster_url ? (
          <img src={movie.poster_url} alt={movie.title} loading="lazy" />
        ) : (
          <div className="poster-fallback">{movie.title.slice(0, 1)}</div>
        )}
        <span className="rank">#{movie.rank}</span>
      </div>
      <div className="card-body">
        <h3>{movie.title}</h3>
        <div className="genres">{movie.genres.slice(0, 3).map((g) => <span key={g}>{g}</span>)}</div>
        {movie.director && <div className="muted">Dir. {movie.director}</div>}
        {movie.explanation && <p className="explanation">“{movie.explanation}”</p>}
        <div className="signals">
          {SIGNALS.filter(([k]) => movie.signals[k] !== undefined).map(([k, label]) => (
            <span key={k} title={k}>{label} {movie.signals[k].toFixed(2)}</span>
          ))}
        </div>
        {userId != null && <FeedbackButtons userId={userId} movieId={movie.movie_id} onDone={onFeedback} />}
      </div>
    </article>
  );
}
