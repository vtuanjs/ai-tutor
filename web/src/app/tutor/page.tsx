import { useState } from "react";
import { Layout, Select } from "antd";
import Sidebar from "./_ui/Sidebar";
import ChatPanel from "./chat/_ui/ChatPanel";
import HintsPanel from "./hints/_ui/HintsPanel";
import SolutionPanel from "./solution/_ui/SolutionPanel";
import { useChatThreads } from "./chat/_logic/useChatThreads";

const PROJECT_OPTIONS = [{ value: "default", label: "AI Tutor" }];

export default function TutorPage() {
  const [collapsed, setCollapsed] = useState(false);
  const [activeTab, setActiveTab] = useState("chat");
  const chatThreads = useChatThreads();

  function handleSelectTab(key: string) {
    setActiveTab(key);
  }

  function handleNewChat() {
    setActiveTab("chat");
    chatThreads.startNewChat();
  }

  function handleLoadThread(id: string) {
    setActiveTab("chat");
    chatThreads.loadThread(id);
  }

  return (
    <Layout className="app-shell">
      <Layout.Sider
        className="app-sidebar-wrap"
        width={260}
        collapsedWidth={64}
        collapsed={collapsed}
        trigger={null}
        theme="dark"
      >
        <Sidebar
          collapsed={collapsed}
          onToggleCollapsed={() => setCollapsed((c) => !c)}
          activeTab={activeTab}
          onSelectTab={handleSelectTab}
          threads={chatThreads.threads}
          activeThreadId={chatThreads.threadId}
          threadsHasMore={chatThreads.threadsHasMore}
          loadingMoreThreads={chatThreads.loadingMoreThreads}
          onLoadMoreThreads={chatThreads.loadMoreThreads}
          onLoadThread={handleLoadThread}
          onTogglePinned={chatThreads.togglePinned}
          onRenameThread={chatThreads.renameThread}
          onDeleteThread={chatThreads.deleteThread}
          onNewChat={handleNewChat}
        />
      </Layout.Sider>
      <Layout>
        <div className="app-topbar">
          <Select
            variant="borderless"
            defaultValue="default"
            options={PROJECT_OPTIONS}
            className="app-topbar-project-select"
            popupMatchSelectWidth={false}
            aria-label="Select project"
          />
        </div>
        <Layout.Content className="app-content">
          {activeTab === "chat" && <ChatPanel chatThreads={chatThreads} />}
          {activeTab === "hints" && <HintsPanel />}
          {activeTab === "solution" && <SolutionPanel />}
        </Layout.Content>
      </Layout>
    </Layout>
  );
}
