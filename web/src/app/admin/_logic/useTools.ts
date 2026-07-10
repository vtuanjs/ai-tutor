import { useCallback, useEffect, useState } from "react";
import { getJSON } from "../../../lib/api";
import type { ToolDetail, ToolPage, ToolSummary } from "../../../lib/types";

const PAGE_SIZE = 20;

// Loads a page of the synced tool catalog (`just sync-tools`) for the Tools
// tab, re-fetching whenever the page offset changes. Mirrors the backend's
// limit/offset + has_more contract (api.admin.list_tools), same shape as
// useEscalations. Read-only: tools.TOOL_REGISTRY stays the runtime source of
// truth.
export function useTools() {
  const [items, setItems] = useState<ToolSummary[]>([]);
  const [hasMore, setHasMore] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [offset, setOffset] = useState(0);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const page = await getJSON<ToolPage>(
        `/admin/tools?limit=${PAGE_SIZE}&offset=${offset}`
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

export function useToolDetail(name: string | null) {
  const [detail, setDetail] = useState<ToolDetail | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (name === null) {
      setDetail(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    setError(null);
    getJSON<ToolDetail>(`/admin/tools/${name}`)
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
  }, [name]);

  return { detail, loading, error };
}
