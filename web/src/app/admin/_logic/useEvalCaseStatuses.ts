import { useCallback, useEffect, useState } from "react";
import { getJSON } from "../../../lib/api";
import type { EvalCaseStatusPage, EvalCaseStatusSummary } from "../../../lib/types";

const PAGE_SIZE = 20;

// Loads a page of a suite's test cases with their derived status
// (NEVER_RUN/PASSED/FAILED/RUNNING), the test-case-first Evaluate list.
// `suiteId` is nullable so a caller can render before a suite is picked.
// Mirrors the backend's limit/offset + has_more contract
// (ai_tutor.api.admin.list_eval_case_statuses), same shape as
// useEscalations. Polls the current page while any case on it is RUNNING,
// since a triggered run's completion isn't pushed to the client.
export function useEvalCaseStatuses(suiteId: string | null) {
  const [items, setItems] = useState<EvalCaseStatusSummary[]>([]);
  const [hasMore, setHasMore] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [offset, setOffset] = useState(0);

  const load = useCallback(async () => {
    if (!suiteId) {
      setItems([]);
      setHasMore(false);
      return;
    }
    setLoading(true);
    setError(null);
    const params = new URLSearchParams({ limit: String(PAGE_SIZE), offset: String(offset) });
    try {
      const page = await getJSON<EvalCaseStatusPage>(
        `/admin/evals/suites/${suiteId}/case-statuses?${params.toString()}`
      );
      setItems(page.items);
      setHasMore(page.has_more);
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  }, [suiteId, offset]);

  useEffect(() => {
    load();
  }, [load]);

  useEffect(() => {
    if (!items.some((c) => c.status === "RUNNING")) return;
    const timer = setInterval(load, 3000);
    return () => clearInterval(timer);
  }, [items, load]);

  return {
    items,
    hasMore,
    loading,
    error,
    offset,
    pageSize: PAGE_SIZE,
    goToPage: (page: number) => setOffset((page - 1) * PAGE_SIZE),
    reload: load,
    resetPage: () => setOffset(0),
  };
}
