import {
  AlertOutlined,
  ApartmentOutlined,
  ApiOutlined,
  BulbOutlined,
  ClockCircleOutlined,
  ClusterOutlined,
  DatabaseOutlined,
  ExperimentOutlined,
  FileTextOutlined,
  LogoutOutlined,
  NodeIndexOutlined,
  RollbackOutlined,
  ToolOutlined,
} from "@ant-design/icons";
import { Button, Flex, Layout, Menu, Typography } from "antd";
import type { MenuProps } from "antd";
import { Outlet, useLocation, useNavigate } from "react-router-dom";
import { logout } from "../../../lib/auth";

const { Sider, Content } = Layout;

// Sidebar nav grouped the way Langfuse groups theirs (Observability /
// Evaluation) — the admin dashboard's stated visual reference. One menu item
// per top-level route; the active section is derived from the URL rather
// than local state so a reload/deep link lands on the right item.
const NAV_ITEMS: MenuProps["items"] = [
  { key: "observability", label: "Observability", type: "group" },
  { key: "/admin/tracing", icon: <NodeIndexOutlined />, label: "Tracing" },
  { key: "/admin/sessions", icon: <ClockCircleOutlined />, label: "Sessions" },
  { key: "evaluation", label: "Evaluation", type: "group" },
  { key: "/admin/evaluate", icon: <ExperimentOutlined />, label: "Evaluations" },
  { key: "tools", label: "Tools", type: "group" },
  { key: "/admin/escalations", icon: <AlertOutlined />, label: "Escalations" },
  { key: "ai-gateway", label: "AI Gateway", type: "group" },
  { key: "/admin/ai-gateway/circuit-breakers", icon: <ApiOutlined />, label: "Circuit Breakers" },
  { key: "/admin/ai-gateway/kv-cache", icon: <DatabaseOutlined />, label: "KV Cache" },
  { key: "/admin/ai-gateway/semantic-cache", icon: <ClusterOutlined />, label: "Semantic Cache" },
  { key: "prompt-management", label: "Prompt management", type: "group" },
  { key: "/admin/prompts", icon: <FileTextOutlined />, label: "Prompts" },
  { key: "/admin/few-shot-examples", icon: <BulbOutlined />, label: "Few-shot examples" },
  { key: "/admin/tools", icon: <ToolOutlined />, label: "Tools" },
  { key: "/admin/tool-domains", icon: <ApartmentOutlined />, label: "Tool domains" },
];

function selectedKeyFor(pathname: string): string {
  const match = (NAV_ITEMS ?? [])
    .filter((item): item is { key: string } => !!item && "key" in item && item.type !== "group")
    .map((item) => item.key as string)
    .find((key) => pathname === key || pathname.startsWith(`${key}/`));
  return match ?? "/admin/tracing";
}

export default function AdminLayout() {
  const navigate = useNavigate();
  const location = useLocation();

  return (
    <Layout style={{ minHeight: "100vh" }}>
      <Sider
        width={240}
        theme="dark"
        style={{ position: "sticky", top: 0, insetInlineStart: 0, height: "100vh", overflow: "auto" }}
      >
        <div className="app-sidebar-wrap">
          <Flex vertical justify="space-between" style={{ minHeight: "100%" }}>
            <Flex vertical gap={12} className="app-sidebar-top">
              <div style={{ padding: "20px 20px 8px" }}>
                <Typography.Title level={4} style={{ margin: 0, color: "inherit" }}>
                  Study Buddy
                </Typography.Title>
                <Typography.Text type="secondary" style={{ fontSize: 12 }}>
                  Admin
                </Typography.Text>
              </div>

              <Menu
                theme="dark"
                mode="inline"
                items={NAV_ITEMS}
                selectedKeys={[selectedKeyFor(location.pathname)]}
                onClick={({ key }) => navigate(key)}
                style={{ borderInlineEnd: "none" }}
              />
            </Flex>

            <Flex vertical align="center" gap={8} className="app-sidebar-footer" style={{ padding: 16 }}>
              <Button
                type="text"
                icon={<RollbackOutlined />}
                onClick={() => navigate("/")}
                block
                style={{ color: "inherit" }}
              >
                Back to tutor
              </Button>
              <Button type="text" icon={<LogoutOutlined />} onClick={logout} block style={{ color: "inherit" }}>
                Sign out
              </Button>
            </Flex>
          </Flex>
        </div>
      </Sider>

      <Layout>
        <Content style={{ padding: 24, overflow: "auto" }}>
          <Outlet />
        </Content>
      </Layout>
    </Layout>
  );
}
