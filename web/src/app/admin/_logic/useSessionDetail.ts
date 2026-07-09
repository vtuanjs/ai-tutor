import { useCallback, useEffect, useState } from "react";
import { getJSON } from "../../../lib/api";
import type { SessionDetail } from "../../../lib/types";

// Loads one trace's waterfall (spans + scores) for the trace detail
// page/drawer. `sessionId` is nullable so a caller (e.g. TraceDrawer, closed
// most of the time) can call this unconditionally without fetching until a
// trace is actually selected.
export function useSessionDetail(sessionId: string | null) {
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
    load();
  }, [load]);

  return { detail, loading, error, reload: load };
}
