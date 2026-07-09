import { useCallback, useEffect, useState } from "react";
import { getJSON, postJSON } from "../../../lib/api";
import type { EvalRunDetail, EvalRunPage, EvalRunSummary, TriggerEvalRunRequest } from "../../../lib/types";

const PAGE_SIZE = 20;

// Lists past eval runs (newest first) and exposes trigger() to start a new
// one (POST /admin/evals/runs — runs in the background, returns immediately
// with status RUNNING). Polls while any listed run is still RUNNING, since
// a triggered run's completion isn't pushed to the client.
export function useEvalRuns() {
  const [items, setItems] = useState<EvalRunSummary[]>([]);
  const [hasMore, setHasMore] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [triggering, setTriggering] = useState(false);
  const [offset, setOffset] = useState(0);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    const params = new URLSearchParams({ limit: String(PAGE_SIZE), offset: String(offset) });
    try {
      const page = await getJSON<EvalRunPage>(`/admin/evals/runs?${params.toString()}`);
      setItems(page.items);
      setHasMore(page.has_more);
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  }, [offset]);

  useEffect(() => {
    load();
  }, [load]);

  useEffect(() => {
    if (!items.some((run) => run.status === "RUNNING")) return;
    const timer = setInterval(load, 3000);
    return () => clearInterval(timer);
  }, [items, load]);

  async function trigger(body: TriggerEvalRunRequest): Promise<boolean> {
    setTriggering(true);
    setError(null);
    try {
      await postJSON<EvalRunSummary>("/admin/evals/runs", body);
      setOffset(0);
      await load();
      return true;
    } catch (err) {
      setError(String(err));
      return false;
    } finally {
      setTriggering(false);
    }
  }

  return {
    items,
    hasMore,
    loading,
    error,
    triggering,
    offset,
    trigger,
    nextPage: () => setOffset((o) => o + PAGE_SIZE),
    prevPage: () => setOffset((o) => Math.max(0, o - PAGE_SIZE)),
    reload: load,
  };
}

export async function fetchEvalRunDetail(runId: string): Promise<EvalRunDetail> {
  return getJSON<EvalRunDetail>(`/admin/evals/runs/${runId}`);
}
