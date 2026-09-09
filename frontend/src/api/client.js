// Axios client wrapper for the CineSense API (Week 8).
// Status: not yet implemented.

import axios from "axios";

const client = axios.create({ baseURL: "http://localhost:8000" });

export default client;
