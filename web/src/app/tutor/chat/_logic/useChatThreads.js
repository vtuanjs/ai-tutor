import { useEffect, useState } from "react";
import { getJSON } from "../../../../lib/api.js";

const THREAD_STORAGE_KEY = "chatThreadId";

export function useChatThreads() {
  const [threads, setThreads] = useState([]);
  const [threadId, setThreadId] = useState(() => sessionStorage.getItem(THREAD_STORAGE_KEY));
  const [messages, setMessages] = useState([]);

  const refreshThreads = async () => {
    try {
      setThreads(await getJSON("/tutor/chat/threads"));
    } catch {
      // backend unreachable; leave the existing list as-is
    }
  };

  async function loadThread(id) {
    try {
      const detail = await getJSON(`/tutor/chat/threads/${encodeURIComponent(id)}`);
      setThreadId(id);
      sessionStorage.setItem(THREAD_STORAGE_KEY, id);
      setMessages(detail.messages);
    } catch (err) {
      setMessages((prev) => [...prev, { role: "error", content: `Couldn't load conversation: ${err}` }]);
    }
  }

  function startNewChat() {
    setThreadId(null);
    sessionStorage.removeItem(THREAD_STORAGE_KEY);
    setMessages([]);
  }

  function setActiveThreadId(id) {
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
