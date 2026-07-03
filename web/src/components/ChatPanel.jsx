import { useEffect, useRef, useState } from "react";
import { Button, Flex, Input, List, Typography } from "antd";
import { PlusOutlined } from "@ant-design/icons";
import { getJSON, streamChat } from "../api.js";
import Markdown from "../Markdown.jsx";

const THREAD_STORAGE_KEY = "chatThreadId";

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

export default function ChatPanel() {
  const [threads, setThreads] = useState([]);
  const [threadId, setThreadId] = useState(() => sessionStorage.getItem(THREAD_STORAGE_KEY));
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);
  const [status, setStatus] = useState(null);
  const logRef = useRef(null);

  const refreshThreads = async () => {
    try {
      setThreads(await getJSON("/tutor/chat/threads"));
    } catch {
      // backend unreachable; leave the existing list as-is
    }
  };

  useEffect(() => {
    refreshThreads();
    if (threadId) loadThread(threadId);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    const el = logRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [messages]);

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

  async function send() {
    const text = input.trim();
    if (!text || sending) return;
    setInput("");
    setSending(true);
    setStatus(statusText({ status: "thinking" }));
    const assistantIndex = messages.length + 1;
    setMessages((prev) => [...prev, { role: "user", content: text }, { role: "assistant", content: "" }]);

    let replyText = "";
    try {
      await streamChat({ message: text, thread_id: threadId }, (event, data) => {
        if (event === "thread") {
          setThreadId(data);
          sessionStorage.setItem(THREAD_STORAGE_KEY, data);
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
      refreshThreads();
    }
  }

  return (
    <Flex className="chat-layout" gap={16}>
      <Flex vertical className="chat-sidebar">
        <Button block icon={<PlusOutlined />} onClick={startNewChat} style={{ marginBottom: 12 }}>
          New chat
        </Button>
        <List
          size="small"
          dataSource={threads}
          locale={{ emptyText: "No conversations yet" }}
          renderItem={(thread) => (
            <List.Item
              className={`chat-thread-item${thread.thread_id === threadId ? " active" : ""}`}
              onClick={() => loadThread(thread.thread_id)}
            >
              <Typography.Text ellipsis className="chat-thread-title">
                {thread.title || "(untitled)"}
              </Typography.Text>
            </List.Item>
          )}
        />
      </Flex>

      <Flex vertical flex={1} className="chat-main">
        <div className="chat-log" ref={logRef}>
          {messages.map((msg, i) => (
            <div key={i} className={`msg ${msg.role}`}>
              {msg.role === "assistant" ? <Markdown text={msg.content} /> : msg.content}
            </div>
          ))}
        </div>
        {status && (
          <Typography.Text type="secondary" className="chat-status-line">
            {status}
          </Typography.Text>
        )}
        <Flex gap={8} align="flex-end" className="chat-input-row">
          <Input.TextArea
            autoSize={{ minRows: 2, maxRows: 6 }}
            placeholder="Ask the tutor anything…"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onPressEnter={(e) => {
              if (!e.shiftKey) {
                e.preventDefault();
                send();
              }
            }}
          />
          <Button type="primary" onClick={send} loading={sending} disabled={!input.trim()}>
            Send
          </Button>
        </Flex>
      </Flex>
    </Flex>
  );
}
