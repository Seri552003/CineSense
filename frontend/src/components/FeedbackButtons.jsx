import { useState } from "react";
import { sendFeedback } from "../api/client";

// Like / dislike / watched buttons. Feedback is logged for retraining and
// invalidates the user's cached recommendations, so we refresh afterwards.
export default function FeedbackButtons({ userId, movieId, onDone }) {
  const [sent, setSent] = useState(null);

  const send = async (feedback) => {
    try {
      await sendFeedback({ user_id: userId, movie_id: movieId, feedback });
      setSent(feedback);
      onDone?.();
    } catch {
      setSent("error");
    }
  };

  return (
    <div className="feedback">
      <button type="button" className={sent === "like" ? "on" : ""} onClick={() => send("like")}>👍</button>
      <button type="button" className={sent === "dislike" ? "on" : ""} onClick={() => send("dislike")}>👎</button>
      <button type="button" className={sent === "watched" ? "on" : ""} onClick={() => send("watched")}>Seen it</button>
      {sent === "error" && <span className="muted">failed</span>}
    </div>
  );
}
