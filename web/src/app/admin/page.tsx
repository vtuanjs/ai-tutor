import { Button, Flex, Tabs, Typography } from "antd";
import { useNavigate } from "react-router-dom";
import { logout } from "../../lib/auth";
import EscalationsTab from "./_ui/EscalationsTab";
import SessionsTab from "./_ui/SessionsTab";
import EvaluateTab from "./_ui/EvaluateTab";

export default function AdminPage() {
  const navigate = useNavigate();

  return (
    <Flex vertical gap={16} style={{ padding: 24, maxWidth: 1200, margin: "0 auto" }}>
      <Flex align="center" justify="space-between">
        <Typography.Title level={3} style={{ margin: 0 }}>
          Admin
        </Typography.Title>
        <Flex gap={8}>
          <Button onClick={() => navigate("/")}>Back to tutor</Button>
          <Button onClick={logout}>Sign out</Button>
        </Flex>
      </Flex>

      <Tabs
        defaultActiveKey="escalations"
        items={[
          { key: "escalations", label: "Escalations", children: <EscalationsTab /> },
          { key: "sessions", label: "Sessions", children: <SessionsTab /> },
          { key: "evaluate", label: "Evaluate", children: <EvaluateTab /> },
        ]}
      />
    </Flex>
  );
}
