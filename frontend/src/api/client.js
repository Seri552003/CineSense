// Axios client wrapper for the CineSense API.
import axios from "axios";

const client = axios.create({
  baseURL: import.meta.env.VITE_API_URL || "http://localhost:8000",
  timeout: 20000,
});

export const getRecommendations = (body) => client.post("/recommendations", body).then((r) => r.data);
export const sendFeedback = (body) => client.post("/feedback", body).then((r) => r.data);
export const searchMovies = (q) => client.get("/movies/search", { params: { q, limit: 8 } }).then((r) => r.data);
export const getHistory = (userId) => client.get(`/users/${userId}/history`, { params: { limit: 12 } }).then((r) => r.data);
export const getMetrics = () => client.get("/metrics").then((r) => r.data);
export const getHealth = () => client.get("/health").then((r) => r.data);

export default client;
