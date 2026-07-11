import { useCallback, useEffect, useState } from "react";
import { getJSON, sendNoContent } from "../../../lib/api";
import type {
  SemanticCacheEntryDetail,
  SemanticCacheEntryPage,
  SemanticCacheEntrySummary,
} from "../../../lib/types";

const PAGE_SIZE = 20;

// Loads a page of semantic (embedding-similarity) cache entries for the AI
// Gateway tab's Semantic Cache panel. Mirrors useEscalations.ts's
// limit/offset + has_more + namespace-filter shape exactly
// (ai_tutor.api.admin.list_semantic_cache_entries).
export function useSemanticCache() {
  const [items, setItems] = useState<SemanticCacheEntrySummary[]>([]);
  const [hasMore, setHasMore] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [offset, setOffset] = useState(0);
  const [namespace, setNamespaceState] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    const params = new URLSearchParams({ limit: String(PAGE_SIZE), offset: String(offset) });
    if (namespace) params.set("namespace", namespace);
    try {
      const page = await getJSON<SemanticCacheEntryPage>(
        `/admin/ai-gateway/semantic-cache?${params.toString()}`
      );
      setItems(page.items);
      setHasMore(page.has_more);
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  }, [offset, namespace]);

  useEffect(() => {
    load();
  }, [load]);

  function setNamespace(value: string | null) {
    setOffset(0);
    setNamespaceState(value);
  }

  async function deleteEntry(id: string) {
    try {
      await sendNoContent(`/admin/ai-gateway/semantic-cache/${encodeURIComponent(id)}`, "DELETE");
      await load();
    } catch (err) {
      setError(String(err));
    }
  }

  async function clearAll() {
    const params = namespace ? `?namespace=${encodeURIComponent(namespace)}` : "";
    try {
      await sendNoContent(`/admin/ai-gateway/semantic-cache/clear${params}`, "POST");
      setOffset(0);
      await load();
    } catch (err) {
      setError(String(err));
    }
  }

  return {
    items,
    hasMore,
    loading,
    error,
    offset,
    pageSize: PAGE_SIZE,
    namespace,
    setNamespace,
    goToPage: (page: number) => setOffset((page - 1) * PAGE_SIZE),
    deleteEntry,
    clearAll,
    reload: load,
  };
}

export function useSemanticCacheEntryDetail(entryId: string | null) {
  const [detail, setDetail] = useState<SemanticCacheEntryDetail | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (entryId === null) {
      setDetail(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    setError(null);
    getJSON<SemanticCacheEntryDetail>(
      `/admin/ai-gateway/semantic-cache/${encodeURIComponent(entryId)}`
    )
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
  }, [entryId]);

  return { detail, loading, error };
}
