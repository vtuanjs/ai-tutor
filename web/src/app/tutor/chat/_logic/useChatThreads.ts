import { useEffect, useState } from "react";
import { getJSON } from "../../../../lib/api";
import type { ChatMessage, ChatThreadDetail, ChatThreadSummary } from "../../../../lib/types";

const THREAD_STORAGE_KEY = "chatThreadId";

export function useChatThreads() {
  const [threads, setThreads] = useState<ChatThreadSummary[]>([]);
  const [threadId, setThreadId] = useState<string | null>(() =>
    sessionStorage.getItem(THREAD_STORAGE_KEY)
  );
  const [messages, setMessages] = useState<ChatMessage[]>([]);

  const refreshThreads = async () => {
    try {
      setThreads(await getJSON<ChatThreadSummary[]>("/tutor/chat/threads"));
    } catch {
      // backend unreachable; leave the existing list as-is
    }
  };

  async function loadThread(id: string) {
    try {
      const detail = await getJSON<ChatThreadDetail>(
        `/tutor/chat/threads/${encodeURIComponent(id)}`
      );
      setThreadId(id);
      sessionStorage.setItem(THREAD_STORAGE_KEY, id);
      setMessages(detail.messages);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        { role: "error", content: `Couldn't load conversation: ${err}` },
      ]);
    }
  }

  function startNewChat() {
    setThreadId(null);
    sessionStorage.removeItem(THREAD_STORAGE_KEY);
    setMessages([]);
  }

  function setActiveThreadId(id: string) {
    setThreadId(id);
    sessionStorage.setItem(THREAD_STORAGE_KEY, id);
  }

  useEffect(() => {
    refreshThreads();
    if (threadId) loadThread(threadId);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return {
    threads,
    threadId,
    messages,
    setMessages,
    loadThread,
    startNewChat,
    setActiveThreadId,
    refreshThreads,
  };
}
