import { useCallback, useEffect, useState } from "react";
import { getJSON } from "../../../lib/api";
import type { EvalCaseStatusPage, EvalCaseStatusSummary } from "../../../lib/types";

// Loads a suite's test cases with their derived status (NEVER_RUN/PASSED/
// FAILED/RUNNING), the test-case-first Evaluate list. `suiteId` is nullable
// so a caller can render before a suite is picked. Polls while any case is
// RUNNING, since a triggered run's completion isn't pushed to the client
// (mirrors the poll effect useEvalRuns used for the runs list).
export function useEvalCaseStatuses(suiteId: string | null) {
  const [items, setItems] = useState<EvalCaseStatusSummary[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    if (!suiteId) {
      setItems([]);
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const page = await getJSON<EvalCaseStatusPage>(
        `/admin/evals/suites/${suiteId}/case-statuses`
      );
      setItems(page.items);
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  }, [suiteId]);

  useEffect(() => {
    load();
  }, [load]);

  useEffect(() => {
    if (!items.some((c) => c.status === "RUNNING")) return;
    const timer = setInterval(load, 3000);
    return () => clearInterval(timer);
  }, [items, load]);

  return { items, loading, error, reload: load };
}
