import { LogoutOutlined } from "@ant-design/icons";
import { Badge, Button, Flex, Typography } from "antd";
import { useAuth } from "../../../hooks/useAuth.js";
import { logout } from "../../../lib/auth.js";
import { useHealth } from "../_logic/useHealth.js";

export default function Header() {
  const { user } = useAuth();
  const { circuits, unreachable } = useHealth();

  const entries = Object.entries(circuits || {});
  const open = entries.filter(([, state]) => state !== "closed");
  const status = unreachable ? "error" : open.length ? "warning" : "success";
  const text = unreachable
    ? "backend unreachable"
    : entries.length
      ? entries.map(([provider, state]) => `${provider}: ${state}`).join(" · ")
      : "gateway ready";

  return (
    <Flex align="center" justify="space-between" className="app-header">
      <Flex align="center" gap={16}>
        <Typography.Title level={4} style={{ margin: 0 }}>
          AI Tutor
        </Typography.Title>
        <Badge status={status} text={<span className="muted">{text}</span>} />
      </Flex>
      <Flex align="center" gap={12}>
        {user && <span className="muted">{user.email}</span>}
        <Button size="small" icon={<LogoutOutlined />} onClick={logout}>
          Sign out
        </Button>
      </Flex>
    </Flex>
  );
}
