import { ReloadOutlined } from "@ant-design/icons";
import { Alert, Button, Flex, Input, Typography } from "antd";
import type { ColumnsType } from "antd/es/table";
import { useNavigate } from "react-router-dom";
import BaseTable from "../../../components/common/BaseTable";
import { type ThreadGroup, useThreadSessions } from "../_logic/useThreadSessions";

// Conversation-level rollup (Langfuse's "Sessions", grouping multiple traces
// together) — each row is one chat thread. Clicking through navigates to a
// full page (/admin/sessions/:threadId) listing every trace in that thread;
// clicking a trace there opens a Drawer (TraceDrawer), same as Langfuse.
export default function SessionsTab() {
  const navigate = useNavigate();
  const { groups, loading, error, filters, setFilters, reload } = useThreadSessions();

  const columns: ColumnsType<ThreadGroup> = [
    {
      title: "Thread",
      dataIndex: "threadId",
      ellipsis: true,
      render: (value: string) => <Typography.Text code>{value}</Typography.Text>,
    },
    {
      title: "Traces",
      key: "turns",
      width: 90,
      render: (_: unknown, group: ThreadGroup) => group.turns.length,
    },
    {
      title: "Cost",
      dataIndex: "totalCostUsd",
      width: 100,
      render: (value: number | null) => (value == null ? "—" : `$${value.toFixed(4)}`),
    },
    {
      title: "Tokens",
      dataIndex: "totalTokens",
      width: 100,
      render: (value: number | null) => value ?? "—",
    },
    {
      title: "User",
      dataIndex: "userEmail",
      width: 200,
      ellipsis: true,
      render: (value: string | null) => value ?? "—",
    },
    {
      title: "Last activity",
      dataIndex: "lastActivity",
      width: 180,
      render: (value: string) => new Date(value).toLocaleString(),
    },
  ];

  return (
    <>
      <Flex align="center" justify="space-between" style={{ marginBottom: 16 }}>
        <Typography.Title level={3} style={{ margin: 0 }}>
          Sessions
        </Typography.Title>
        <Button icon={<ReloadOutlined />} onClick={reload} loading={loading}>
          Refresh
        </Button>
      </Flex>

      <Flex gap={12} style={{ marginBottom: 16 }}>
        <Input
          placeholder="Filter by thread ID"
          allowClear
          value={filters.threadId}
          onChange={(e) => setFilters((f) => ({ ...f, threadId: e.target.value }))}
          style={{ maxWidth: 320 }}
        />
        <Input
          placeholder="Filter by user email"
          allowClear
          value={filters.userEmail}
          onChange={(e) => setFilters((f) => ({ ...f, userEmail: e.target.value }))}
          style={{ maxWidth: 320 }}
        />
      </Flex>

      {error && <Alert type="error" message={error} showIcon style={{ marginBottom: 16 }} />}

      <BaseTable<ThreadGroup>
        rowKey="threadId"
        loading={loading}
        columns={columns}
        dataSource={groups}
        pageSize={20}
        onRow={(group) => ({
          onClick: () => navigate(`/admin/sessions/${group.threadId}`),
          style: { cursor: "pointer" },
        })}
      />
    </>
  );
}
