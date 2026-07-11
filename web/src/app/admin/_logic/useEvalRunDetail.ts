import { useCallback, useEffect, useState } from "react";
import { getJSON } from "../../../lib/api";
import type { EvalRunDetail } from "../../../lib/types";

// Loads one eval run's full detail (its case-by-case results) for the Run
// drawer. Nullable `runId` (mirrors useSessionDetail/useEvalCaseHistory) so a
// caller can call this unconditionally before a row is selected.
export function useEvalRunDetail(runId: string | null, active = true) {
  const [detail, setDetail] = useState<EvalRunDetail | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    if (!runId) {
      setDetail(null);
      return;
    }
    setLoading(true);
    setError(null);
    try {
      setDetail(await getJSON<EvalRunDetail>(`/admin/evals/runs/${runId}`));
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  }, [runId]);

  useEffect(() => {
    if (!active) return;
    load();
  }, [load, active]);

  return { detail, loading, error, reload: load };
}
