// Bare fetch wrappers with no auth awareness — used directly by lib/auth.js
// for the /auth/* endpoints themselves (login/refresh/logout can't depend on
// the authenticated client in lib/api.js, which depends on this module for
// its retry-after-401 fallback). `credentials: "include"` is required on
// every call so the browser sends/receives the HttpOnly refresh-token cookie.

import { apiUrl } from "./config.js";

export class HttpError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

async function parseErrorMessage(res) {
  const detail = await res.json().catch(() => null);
  return detail?.detail || `HTTP ${res.status}`;
}

export async function rawGet(url, headers) {
  const res = await fetch(apiUrl(url), { headers, credentials: "include" });
  if (!res.ok) throw new HttpError(res.status, await parseErrorMessage(res));
  return res.status === 204 ? null : res.json();
}

export async function rawPost(url, body, headers) {
  const res = await fetch(apiUrl(url), {
    method: "POST",
    headers: { "Content-Type": "application/json", ...headers },
    body: body !== undefined ? JSON.stringify(body) : undefined,
    credentials: "include",
  });
  if (!res.ok) throw new HttpError(res.status, await parseErrorMessage(res));
  return res.status === 204 ? null : res.json();
}
