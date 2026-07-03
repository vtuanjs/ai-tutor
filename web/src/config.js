// Backend base URL, empty by default so requests are relative to the
// current origin (dev: proxied by Vite to VITE_API_URL, see vite.config.js;
// prod: same-origin, FastAPI serves the built app directly).
export const API_URL = import.meta.env.VITE_API_URL ?? "";
