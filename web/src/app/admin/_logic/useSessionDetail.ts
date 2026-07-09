import { useCallback, useEffect, useState } from "react";
import { getJSON } from "../../../lib/api";
import type { SessionDetail } from "../../../lib/types";

const POLL_INTERVAL_MS = 3000;

// Loads one trace's waterfall (spans + scores) for the trace detail
// page/drawer. `sessionId` is nullable so a caller (e.g. TraceDrawer, closed
// most of the time) can call this unconditionally without fetching until a
// trace is actually selected. `active` gates both the initial load and the
// poll loop below — a caller passes `false` while its drawer isn't the one
// currently on top (e.g. TraceDrawer opened over EvalCaseDrawer), so a
// hidden drawer doesn't keep refetching in the background.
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

  // A session still in progress has no `ended_at` yet — poll until it does,
  // so a drawer opened on a running eval case's trace shows the run
  // finishing rather than a stale one-time snapshot.
  const isRunning = active && detail !== null && detail.ended_at === null;

  useEffect(() => {
    if (!isRunning) return;
    const timer = setInterval(load, POLL_INTERVAL_MS);
    return () => clearInterval(timer);
  }, [isRunning, load]);

  return { detail, loading, error, reload: load };
}
