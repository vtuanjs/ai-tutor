import {
  AlertOutlined,
  ClockCircleOutlined,
  ExperimentOutlined,
  LogoutOutlined,
  NodeIndexOutlined,
  RollbackOutlined,
} from "@ant-design/icons";
import { Layout, Menu, Typography } from "antd";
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
      <Sider width={240} theme="dark" style={{ display: "flex", flexDirection: "column" }}>
        <div style={{ padding: "20px 20px 8px" }}>
          <Typography.Title level={4} style={{ margin: 0, color: "inherit" }}>
            AI Platform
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
          style={{ flex: 1, borderInlineEnd: "none" }}
        />

        <Menu
          theme="dark"
          mode="inline"
          selectable={false}
          style={{ borderInlineEnd: "none" }}
          items={[
            { key: "back", icon: <RollbackOutlined />, label: "Back to tutor" },
            { key: "logout", icon: <LogoutOutlined />, label: "Sign out" },
          ]}
          onClick={({ key }) => (key === "back" ? navigate("/") : logout())}
        />
      </Sider>

      <Layout>
        <Content style={{ padding: 24, overflow: "auto" }}>
          <Outlet />
        </Content>
      </Layout>
    </Layout>
  );
}
