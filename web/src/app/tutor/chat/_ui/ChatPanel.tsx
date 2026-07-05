import { useEffect, useRef, useState, type ClipboardEvent } from "react";
import { Button, Flex, Input, List, Typography } from "antd";
import { PaperClipOutlined, PlusOutlined } from "@ant-design/icons";
import Markdown from "../../../../components/common/Markdown";
import { useChatThreads } from "../_logic/useChatThreads";
import { useChatStream } from "../_logic/useChatStream";
import { useImageAttachment } from "../../../../hooks/useImageAttachment";
import { useImageDropZone } from "../../../../hooks/useImageDropZone";

export default function ChatPanel() {
  const [input, setInput] = useState("");
  const logRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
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
  const image = useImageAttachment();
  const { isDragging, dropHandlers } = useImageDropZone(image);

  useEffect(() => {
    const el = logRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [messages]);

  function handleSend() {
    const text = input.trim();
    if (!text) return;
    setInput("");
    send(text, image.path);
    image.clear();
  }

  function handlePaste(e: ClipboardEvent<HTMLTextAreaElement>) {
    const file = [...e.clipboardData.files].find((f) => f.type.startsWith("image/"));
    if (file) image.attach(file);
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

      <Flex
        vertical
        flex={1}
        className={`chat-main${isDragging ? " drag-active" : ""}`}
        {...dropHandlers}
      >
        <div className="chat-log" ref={logRef}>
          {messages.map((msg, i) => (
            <div key={i} className={`msg ${msg.role}`}>
              {msg.role === "error" ? msg.content : <Markdown text={msg.content} />}
            </div>
          ))}
          {isDragging && <div className="drop-overlay">Drop image to attach</div>}
        </div>
        {status && (
          <Typography.Text type="secondary" className="chat-status-line">
            {status}
          </Typography.Text>
        )}
        {image.previewUrl && (
          <div className="chat-image-preview">
            <img src={image.previewUrl} alt="attached" />
            <Button size="small" onClick={image.clear}>
              Remove
            </Button>
            {image.uploading && <Typography.Text type="secondary">Uploading…</Typography.Text>}
          </div>
        )}
        {image.error && (
          <Typography.Text type="danger" className="chat-status-line">
            {image.error}
          </Typography.Text>
        )}
        <Flex gap={8} align="flex-end" className="chat-input-row">
          <input
            ref={fileInputRef}
            type="file"
            accept="image/png,image/jpeg,image/webp,image/gif"
            style={{ display: "none" }}
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) image.attach(file);
              e.target.value = "";
            }}
          />
          <Button icon={<PaperClipOutlined />} onClick={() => fileInputRef.current?.click()} />
          <Input.TextArea
            autoSize={{ minRows: 2, maxRows: 6 }}
            placeholder="Ask the tutor anything…"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onPaste={handlePaste}
            onPressEnter={(e) => {
              if (!e.shiftKey) {
                e.preventDefault();
                handleSend();
              }
            }}
          />
          <Button
            type="primary"
            onClick={handleSend}
            loading={sending || image.uploading}
            disabled={!input.trim()}
          >
            Send
          </Button>
        </Flex>
      </Flex>
    </Flex>
  );
}
