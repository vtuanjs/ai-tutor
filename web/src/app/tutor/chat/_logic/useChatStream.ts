import { useState } from "react";
import { streamChat } from "../../../../lib/api.js";

// Maps the backend's `status` event kind (ai_tutor.status.emit_status) to
// the live status line shown above the input while a reply is in flight.
function statusText({ status, agent, tool }) {
  switch (status) {
    case "orchestrating":
      return "Orchestrating…";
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

  async function send(text, imagePath) {
    if (!text || sending) return;
    setSending(true);
    setStatus(statusText({ status: "orchestrating" }));
    const assistantIndex = messages.length + 1;
    // Mirror what the server persists (message text + a markdown image
    // link) in the locally-appended bubble too, so an attached image
    // renders inline immediately instead of only after a thread reload.
    const displayText = imagePath ? `${text}\n\n![attached image](${imagePath})` : text;
    setMessages((prev) => [
      ...prev,
      { role: "user", content: displayText },
      { role: "assistant", content: "" },
    ]);

    let replyText = "";
    try {
      await streamChat(
        { message: text, thread_id: threadId, image_path: imagePath || null },
        (event, data) => {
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
        }
      );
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
