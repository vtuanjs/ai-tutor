import { useSyncExternalStore } from "react";
import { getAuthState, subscribeAuth } from "../lib/auth.js";

// Thin React binding over lib/auth.js's external store — `status` is one of
// "loading" | "authenticated" | "unauthenticated".
export function useAuth() {
  return useSyncExternalStore(subscribeAuth, getAuthState);
}
