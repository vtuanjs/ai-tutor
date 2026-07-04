// Auth store: holds the short-lived access token (in memory + localStorage,
// so an open tab survives a reload) and the current-user session state, and
// exposes it to React via the useSyncExternalStore-friendly subscribe/get
// pair in hooks/useAuth.js. The long-lived refresh token never touches JS —
// it's an HttpOnly cookie the browser attaches automatically to /auth/refresh
// and /auth/logout (see src/auth/router.py).

import { HttpError, rawGet, rawPost } from "./http.js";

const TOKEN_KEY = "ai_tutor_access_token";

let accessToken = localStorage.getItem(TOKEN_KEY);
let state = { status: "loading", user: null };
const listeners = new Set();

function setToken(token) {
  accessToken = token;
  if (token) localStorage.setItem(TOKEN_KEY, token);
  else localStorage.removeItem(TOKEN_KEY);
}

function setState(patch) {
  state = { ...state, ...patch };
  listeners.forEach((listener) => listener());
}

export function getToken() {
  return accessToken;
}

export function getAuthState() {
  return state;
}

export function subscribeAuth(listener) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

async function loadCurrentUser() {
  const user = await rawGet("/auth/me", { Authorization: `Bearer ${accessToken}` });
  setState({ status: "authenticated", user });
}

// Exchanges the refresh-token cookie for a fresh access token. Coalesces
// concurrent callers (e.g. several /tutor/* calls 401ing at once) into a
// single network request instead of racing separate refreshes.
let refreshPromise = null;
export function refreshAccessToken() {
  if (!refreshPromise) {
    refreshPromise = rawPost("/auth/refresh")
      .then((data) => {
        setToken(data.access_token);
        return data.access_token;
      })
      .finally(() => {
        refreshPromise = null;
      });
  }
  return refreshPromise;
}

// Runs once at app boot: the access token is short-lived (30 min default)
// and not worth trusting after a reload, so always mint a fresh one from the
// refresh cookie before loading the profile.
export async function initAuth() {
  try {
    await refreshAccessToken();
    await loadCurrentUser();
  } catch {
    setToken(null);
    setState({ status: "unauthenticated", user: null });
  }
}

export async function login(email, password) {
  const data = await rawPost("/auth/login", { email, password });
  setToken(data.access_token);
  await loadCurrentUser();
}

export async function logout() {
  try {
    await rawPost("/auth/logout");
  } catch {
    // best-effort; local session is cleared regardless
  }
  setToken(null);
  setState({ status: "unauthenticated", user: null });
}

// Called by lib/api.js when a /tutor/* call still 401s after a refresh
// attempt — the refresh token itself is gone/expired, so drop back to
// logged-out state and let the route guard redirect to /login.
export function handleSessionExpired() {
  setToken(null);
  setState({ status: "unauthenticated", user: null });
}

export { HttpError };
