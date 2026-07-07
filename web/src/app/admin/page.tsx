import { Alert, Button, Flex, Select, Table, Tag, Typography } from "antd";
import type { ColumnsType } from "antd/es/table";
import { useNavigate } from "react-router-dom";
import { logout } from "../../lib/auth";
import type { EscalationStatus, EscalationSummary } from "../../lib/types";
import { useEscalations } from "./_logic/useEscalations";
import { STATUS_COLORS, STATUS_OPTIONS } from "./_ui/constants";

export default function AdminPage() {
  const navigate = useNavigate();
  const {
    items,
    hasMore,
    loading,
    error,
    offset,
    filters,
    setStatusFilter,
    setSourceFilter,
    nextPage,
    prevPage,
  } = useEscalations();

  const columns: ColumnsType<EscalationSummary> = [
    {
      title: "Status",
      dataIndex: "status",
      width: 130,
      render: (status: EscalationStatus) => <Tag color={STATUS_COLORS[status]}>{status}</Tag>,
    },
    {
      title: "Name",
      dataIndex: "name",
      width: 200,
      render: (name: string | null) =>
        name || <Typography.Text type="secondary">—</Typography.Text>,
    },
    { title: "Question", dataIndex: "question", ellipsis: true },
    { title: "Source", dataIndex: "source", width: 120 },
    { title: "Domain", dataIndex: "tool_domain", width: 130 },
    {
      title: "Created",
      dataIndex: "created_at",
      width: 180,
      render: (value: string) => new Date(value).toLocaleString(),
    },
  ];

  return (
    <Flex vertical gap={16} style={{ padding: 24, maxWidth: 1100, margin: "0 auto" }}>
      <Flex align="center" justify="space-between">
        <Typography.Title level={3} style={{ margin: 0 }}>
          Escalations
        </Typography.Title>
        <Flex gap={8}>
          <Button onClick={() => navigate("/")}>Back to tutor</Button>
          <Button onClick={logout}>Sign out</Button>
        </Flex>
      </Flex>

      <Flex gap={12} wrap="wrap">
        <Select
          allowClear
          placeholder="Filter by status"
          style={{ minWidth: 180 }}
          value={filters.status ?? undefined}
          options={STATUS_OPTIONS}
          onChange={(value) => setStatusFilter((value as EscalationStatus) ?? null)}
        />
        <Select
          allowClear
          placeholder="Filter by source"
          style={{ minWidth: 180 }}
          value={filters.source ?? undefined}
          options={[{ value: "ai_tutor", label: "ai_tutor" }]}
          onChange={(value) => setSourceFilter((value as string) ?? null)}
        />
      </Flex>

      {error && <Alert type="error" message={error} showIcon />}

      <Table<EscalationSummary>
        rowKey="id"
        loading={loading}
        columns={columns}
        dataSource={items}
        pagination={false}
        onRow={(record) => ({
          onClick: () => navigate(`/admin/escalations/${record.id}`),
          style: { cursor: "pointer" },
        })}
      />

      <Flex gap={8} justify="flex-end">
        <Button disabled={offset === 0 || loading} onClick={prevPage}>
          Previous
        </Button>
        <Button disabled={!hasMore || loading} onClick={nextPage}>
          Next
        </Button>
      </Flex>
    </Flex>
  );
}
