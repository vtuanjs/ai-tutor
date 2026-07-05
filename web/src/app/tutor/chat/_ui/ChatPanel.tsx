import { useEffect, useRef, useState, type ClipboardEvent } from "react";
import { Button, Flex, Input, List, Typography } from "antd";
import { PaperClipOutlined, PlusOutlined, PushpinFilled, PushpinOutlined } from "@ant-design/icons";
import Markdown from "../../../../components/common/Markdown";
import { useChatThreads } from "../_logic/useChatThreads";
import { useChatStream } from "../_logic/useChatStream";
import { useImageAttachment } from "../../../../hooks/useImageAttachment";
import { useImageDropZone } from "../../../../hooks/useImageDropZone";

// Scrolling within this many px of an edge triggers loading the next page —
// close enough to feel instant, far enough to start the fetch before the
// user actually hits the edge.
const SCROLL_LOAD_THRESHOLD_PX = 80;

export default function ChatPanel() {
  const [input, setInput] = useState("");
  const logRef = useRef<HTMLDivElement>(null);
  const sidebarRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const prevLogScrollHeightRef = useRef<number | null>(null);
  const {
    threads,
    threadsHasMore,
    loadingMoreThreads,
    loadMoreThreads,
    togglePinned,
    threadId,
    messages,
    setMessages,
    hasMoreMessages,
    loadingMoreMessages,
    loadOlderMessages,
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
    if (!el) return;
    if (prevLogScrollHeightRef.current !== null) {
      // Older messages were just prepended — keep whatever the user was
      // looking at in view instead of yanking the scroll back to the top.
      el.scrollTop += el.scrollHeight - prevLogScrollHeightRef.current;
      prevLogScrollHeightRef.current = null;
    } else {
      el.scrollTop = el.scrollHeight;
    }
  }, [messages]);

  function handleLogScroll() {
    const el = logRef.current;
    if (!el || loadingMoreMessages || !hasMoreMessages) return;
    if (el.scrollTop < SCROLL_LOAD_THRESHOLD_PX) {
      prevLogScrollHeightRef.current = el.scrollHeight;
      loadOlderMessages();
    }
  }

  function handleSidebarScroll() {
    const el = sidebarRef.current;
    if (!el || loadingMoreThreads || !threadsHasMore) return;
    if (el.scrollHeight - el.scrollTop - el.clientHeight < SCROLL_LOAD_THRESHOLD_PX) {
      loadMoreThreads();
    }
  }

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
        <div className="chat-thread-list" ref={sidebarRef} onScroll={handleSidebarScroll}>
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
                <Button
                  type="text"
                  size="small"
                  className={`chat-thread-pin${thread.pinned ? " pinned" : ""}`}
                  aria-label={thread.pinned ? "Unpin conversation" : "Pin conversation"}
                  icon={thread.pinned ? <PushpinFilled /> : <PushpinOutlined />}
                  onClick={(e) => {
                    e.stopPropagation();
                    togglePinned(thread.thread_id, !thread.pinned);
                  }}
                />
              </List.Item>
            )}
          />
          {loadingMoreThreads && (
            <Typography.Text type="secondary" className="chat-thread-list-status">
              Loading more…
            </Typography.Text>
          )}
        </div>
      </Flex>

      <Flex
        vertical
        flex={1}
        className={`chat-main${isDragging ? " drag-active" : ""}`}
        {...dropHandlers}
      >
        <div className="chat-log" ref={logRef} onScroll={handleLogScroll}>
          {loadingMoreMessages && (
            <Typography.Text type="secondary" className="chat-log-status">
              Loading earlier messages…
            </Typography.Text>
          )}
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
