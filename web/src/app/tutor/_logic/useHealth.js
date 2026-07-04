import { useEffect, useState } from "react";
import { getJSON } from "../../../lib/api.js";

const HEALTH_POLL_MS = 10_000;

export function useHealth() {
  const [circuits, setCircuits] = useState(null);
  const [unreachable, setUnreachable] = useState(false);

  useEffect(() => {
    let cancelled = false;
    async function poll() {
      try {
        const body = await getJSON("/health");
        if (!cancelled) {
          setCircuits(body.circuits);
          setUnreachable(false);
        }
      } catch {
        if (!cancelled) setUnreachable(true);
      }
    }
    poll();
    const id = setInterval(poll, HEALTH_POLL_MS);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, []);

  return { circuits, unreachable };
}
