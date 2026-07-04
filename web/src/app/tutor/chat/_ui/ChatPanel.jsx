import { useEffect, useRef, useState } from "react";
import { Button, Flex, Input, List, Typography } from "antd";
import { PlusOutlined } from "@ant-design/icons";
import Markdown from "../../../../components/common/Markdown.jsx";
import { useChatThreads } from "../_logic/useChatThreads.js";
import { useChatStream } from "../_logic/useChatStream.js";

export default function ChatPanel() {
  const [input, setInput] = useState("");
  const logRef = useRef(null);
  const {
    threads,
    threadId,
    messages,
    setMessages,
    loadThread,
    startNewChat,
    setActiveThreadId,
    refreshThreads,
  } = useChatThreads();
  const { send, sending, status } = useChatStream({
    threadId,
    setActiveThreadId,
    messages,
    setMessages,
    onSent: refreshThreads,
  });

  useEffect(() => {
    const el = logRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [messages]);

  function handleSend() {
    const text = input.trim();
    if (!text) return;
    setInput("");
    send(text);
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
                handleSend();
              }
            }}
          />
          <Button type="primary" onClick={handleSend} loading={sending} disabled={!input.trim()}>
            Send
          </Button>
        </Flex>
      </Flex>
    </Flex>
  );
}
