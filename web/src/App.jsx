import { Layout, Tabs } from "antd";
import Header from "./components/Header.jsx";
import ChatPanel from "./components/ChatPanel.jsx";
import HintsPanel from "./components/HintsPanel.jsx";
import SolutionPanel from "./components/SolutionPanel.jsx";

const TABS = [
  { key: "chat", label: "Chat", children: <ChatPanel /> },
  { key: "hints", label: "Hints", children: <HintsPanel /> },
  { key: "solution", label: "Solution", children: <SolutionPanel /> },
];

export default function App() {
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
