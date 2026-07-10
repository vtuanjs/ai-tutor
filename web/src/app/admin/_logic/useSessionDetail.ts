import { useCallback, useEffect, useState } from "react";
import { getJSON } from "../../../lib/api";
import type { SessionDetail } from "../../../lib/types";

// Loads one trace's waterfall (spans + scores) for the trace detail
// page/drawer. `sessionId` is nullable so a caller (e.g. TraceDrawer, closed
// most of the time) can call this unconditionally without fetching until a
// trace is actually selected. `active` gates the initial load — a caller
// passes `false` while its drawer isn't the one currently on top (e.g.
// TraceDrawer opened over EvalCaseDrawer), so a hidden drawer doesn't
// refetch in the background. A still-running session (`ended_at === null`)
// is no longer auto-polled — call `reload` from a manual refresh button
// instead.
export function useSessionDetail(sessionId: string | null, active = true) {
  const [detail, setDetail] = useState<SessionDetail | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    if (!sessionId) {
      setDetail(null);
      return;
    }
    setLoading(true);
    setError(null);
    try {
      setDetail(await getJSON<SessionDetail>(`/admin/sessions/${sessionId}`));
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  }, [sessionId]);

  useEffect(() => {
    if (!active) return;
    load();
  }, [load, active]);

  return { detail, loading, error, reload: load };
}
