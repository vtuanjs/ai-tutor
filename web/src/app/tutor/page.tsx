import { Layout, Tabs } from "antd";
import Header from "./_ui/Header.jsx";
import ChatPanel from "./chat/_ui/ChatPanel.jsx";
import HintsPanel from "./hints/_ui/HintsPanel.jsx";
import SolutionPanel from "./solution/_ui/SolutionPanel.jsx";

const TABS = [
  { key: "chat", label: "Chat", children: <ChatPanel /> },
  { key: "hints", label: "Hints", children: <HintsPanel /> },
  { key: "solution", label: "Solution", children: <SolutionPanel /> },
];

export default function TutorPage() {
  return (
    <Layout className="app-shell">
      <Layout.Header className="app-header-bar">
        <Header />
      </Layout.Header>
      <Layout.Content className="app-content">
        <Tabs defaultActiveKey="chat" items={TABS} />
      </Layout.Content>
    </Layout>
  );
}
