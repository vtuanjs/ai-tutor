import { useEffect, useState } from "react";
import { getJSON } from "../../../lib/api";
import type { CircuitState } from "../../../lib/types";

const HEALTH_POLL_MS = 10_000;

interface HealthResponse {
  circuits: CircuitState;
}

export function useHealth() {
  const [circuits, setCircuits] = useState<CircuitState | null>(null);
  const [unreachable, setUnreachable] = useState(false);

  useEffect(() => {
    let cancelled = false;
    async function poll() {
      try {
        const body = await getJSON<HealthResponse>("/health");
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
