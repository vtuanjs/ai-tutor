import { useState } from "react";
import { streamChat } from "../../../../lib/api.js";

// Maps the backend's `status` event kind (ai_tutor.status.emit_status) to
// the live status line shown above the input while a reply is in flight.
function statusText({ status, agent, tool }) {
  switch (status) {
    case "thinking":
      return "Thinking…";
    case "delegating":
      return `Delegating to ${agent}…`;
    case "calling_tool":
      return `Calling tool ${tool}…`;
    case "answering":
      return "Answering…";
    default:
      return null;
  }
}

export function useChatStream({ threadId, setActiveThreadId, messages, setMessages, onSent }) {
  const [sending, setSending] = useState(false);
  const [status, setStatus] = useState(null);

  async function send(text) {
    if (!text || sending) return;
    setSending(true);
    setStatus(statusText({ status: "thinking" }));
    const assistantIndex = messages.length + 1;
    setMessages((prev) => [...prev, { role: "user", content: text }, { role: "assistant", content: "" }]);

    let replyText = "";
    try {
      await streamChat({ message: text, thread_id: threadId }, (event, data) => {
        if (event === "thread") {
          setActiveThreadId(data);
        } else if (event === "status") {
          setStatus(statusText(JSON.parse(data)));
        } else if (event === "token") {
          setStatus(null);
          replyText += data;
          const snapshot = replyText;
          setMessages((prev) => {
            const next = [...prev];
            next[assistantIndex] = { role: "assistant", content: snapshot };
            return next;
          });
        } else if (event === "error") {
          setMessages((prev) => [...prev, { role: "error", content: data }]);
        }
      });
    } catch (err) {
      setMessages((prev) => [...prev, { role: "error", content: String(err) }]);
    } finally {
      setMessages((prev) =>
        prev[assistantIndex] && !prev[assistantIndex].content
          ? prev.filter((_, i) => i !== assistantIndex)
          : prev
      );
      setSending(false);
      setStatus(null);
      onSent?.();
    }
  }

  return { send, sending, status };
}
