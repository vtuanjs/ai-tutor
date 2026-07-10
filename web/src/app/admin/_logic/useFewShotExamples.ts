import { useCallback, useEffect, useState } from "react";
import { getJSON } from "../../../lib/api";
import type {
  FewShotExampleDetail,
  FewShotExamplePage,
  FewShotExampleSummary,
} from "../../../lib/types";

const PAGE_SIZE = 20;

// Loads a page of the synced few-shot example bank (`just sync-examples`)
// for the Few-shot examples tab, re-fetching whenever the page offset
// changes. Mirrors the backend's limit/offset + has_more contract
// (api.admin.list_examples), same shape as useEscalations/useTools.
// Read-only: data/few_shot_examples/*/*.yaml stays the runtime source of
// truth.
export function useFewShotExamples() {
  const [items, setItems] = useState<FewShotExampleSummary[]>([]);
  const [hasMore, setHasMore] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [offset, setOffset] = useState(0);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const page = await getJSON<FewShotExamplePage>(
        `/admin/examples?limit=${PAGE_SIZE}&offset=${offset}`
      );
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

  return {
    items,
    hasMore,
    loading,
    error,
    offset,
    pageSize: PAGE_SIZE,
    goToPage: (page: number) => setOffset((page - 1) * PAGE_SIZE),
    reload: load,
  };
}

export function useFewShotExampleDetail(key: string | null) {
  const [detail, setDetail] = useState<FewShotExampleDetail | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (key === null) {
      setDetail(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    setError(null);
    getJSON<FewShotExampleDetail>(`/admin/examples/${key}`)
      .then((result) => {
        if (!cancelled) setDetail(result);
      })
      .catch((err) => {
        if (!cancelled) setError(String(err));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [key]);

  return { detail, loading, error };
}
