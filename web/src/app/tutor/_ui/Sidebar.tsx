import type { UIEvent } from "react";
import { Badge, Button, Flex, List, Menu, Typography } from "antd";
import {
  BulbOutlined,
  LogoutOutlined,
  MenuFoldOutlined,
  MenuUnfoldOutlined,
  MessageOutlined,
  PlusOutlined,
  PushpinFilled,
  PushpinOutlined,
  SolutionOutlined,
} from "@ant-design/icons";
import { useAuth } from "../../../hooks/useAuth";
import { logout } from "../../../lib/auth";
import { useHealth } from "../_logic/useHealth";
import type { ChatThreadSummary } from "../../../lib/types";

const NAV_ITEMS = [
  { key: "chat", icon: <MessageOutlined />, label: "Chat" },
  { key: "hints", icon: <BulbOutlined />, label: "Hints" },
  { key: "solution", icon: <SolutionOutlined />, label: "Solution" },
];

interface SidebarProps {
  collapsed: boolean;
  onToggleCollapsed: () => void;
  activeTab: string;
  onSelectTab: (key: string) => void;
  threads: ChatThreadSummary[];
  activeThreadId: string | null;
  threadsHasMore: boolean;
  loadingMoreThreads: boolean;
  onLoadMoreThreads: () => void;
  onLoadThread: (id: string) => void;
  onTogglePinned: (id: string, pinned: boolean) => void;
  onNewChat: () => void;
}

export default function Sidebar({
  collapsed,
  onToggleCollapsed,
  activeTab,
  onSelectTab,
  threads,
  activeThreadId,
  threadsHasMore,
  loadingMoreThreads,
  onLoadMoreThreads,
  onLoadThread,
  onTogglePinned,
  onNewChat,
}: SidebarProps) {
  const { user } = useAuth();
  const { circuits, unreachable } = useHealth();

  const entries = Object.entries(circuits || {});
  const open = entries.filter(([, state]) => state !== "closed");
  const status = unreachable ? "error" : open.length ? "warning" : "success";
  const healthText = unreachable
    ? "backend unreachable"
    : entries.length
      ? entries.map(([provider, state]) => `${provider}: ${state}`).join(" · ")
      : "gateway ready";

  function handleSidebarScroll(e: UIEvent<HTMLDivElement>) {
    const el = e.currentTarget;
    if (loadingMoreThreads || !threadsHasMore) return;
    if (el.scrollHeight - el.scrollTop - el.clientHeight < 80) {
      onLoadMoreThreads();
    }
  }

  return (
    <Flex
      vertical
      className={`app-sidebar${collapsed ? " collapsed" : ""}`}
      justify="space-between"
    >
      <Flex vertical gap={12} className="app-sidebar-top">
        <Flex align="center" justify={collapsed ? "center" : "space-between"}>
          {!collapsed && (
            <Typography.Title level={5} style={{ margin: 0 }}>
              AI Tutor
            </Typography.Title>
          )}
          <Button
            type="text"
            size="small"
            icon={collapsed ? <MenuUnfoldOutlined /> : <MenuFoldOutlined />}
            onClick={onToggleCollapsed}
          />
        </Flex>

        <Menu
          mode="inline"
          selectedKeys={[activeTab]}
          items={NAV_ITEMS}
          onClick={({ key }) => onSelectTab(key)}
          inlineCollapsed={collapsed}
        />

        {activeTab === "chat" && (
          <>
            <Button
              block={!collapsed}
              icon={<PlusOutlined />}
              onClick={onNewChat}
              title="New chat"
            >
              {!collapsed && "New chat"}
            </Button>

            {!collapsed && (
              <div className="chat-thread-list" onScroll={handleSidebarScroll}>
                <List
                  size="small"
                  dataSource={threads}
                  locale={{ emptyText: "No conversations yet" }}
                  renderItem={(thread) => (
                    <List.Item
                      className={`chat-thread-item${
                        thread.thread_id === activeThreadId ? " active" : ""
                      }`}
                      onClick={() => onLoadThread(thread.thread_id)}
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
                          onTogglePinned(thread.thread_id, !thread.pinned);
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
            )}
          </>
        )}
      </Flex>

      <Flex vertical gap={8} className="app-sidebar-footer">
        {!collapsed && <Badge status={status} text={<span className="muted">{healthText}</span>} />}
        {!collapsed && user && (
          <Typography.Text ellipsis className="muted">
            {user.email}
          </Typography.Text>
        )}
        <Button
          size="small"
          icon={<LogoutOutlined />}
          onClick={logout}
          title="Sign out"
          block={!collapsed}
        >
          {!collapsed && "Sign out"}
        </Button>
      </Flex>
    </Flex>
  );
}
