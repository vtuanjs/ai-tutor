import { useCallback, useEffect, useState } from "react";
import { getJSON } from "../../../lib/api";
import type { EvalCaseHistoryResponse } from "../../../lib/types";

// Loads one test case's full run history within a suite, for the case
// detail drawer. Nullable params (mirrors useSessionDetail) so a caller can
// call this unconditionally before a case is selected.
export function useEvalCaseHistory(
  suiteId: string | null,
  caseId: string | null,
  active = true
) {
  const [detail, setDetail] = useState<EvalCaseHistoryResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    if (!suiteId || !caseId) {
      setDetail(null);
      return;
    }
    setLoading(true);
    setError(null);
    try {
      setDetail(
        await getJSON<EvalCaseHistoryResponse>(
          `/admin/evals/suites/${suiteId}/cases/${caseId}/history`
        )
      );
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  }, [suiteId, caseId]);

  useEffect(() => {
    if (!active) return;
    load();
  }, [load, active]);

  return { detail, loading, error, reload: load };
}
