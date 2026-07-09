import { Alert, Button, Flex, Select, Table, Tag, Typography } from "antd";
import type { ColumnsType } from "antd/es/table";
import { useNavigate } from "react-router-dom";
import type { SessionSummary, TraceSessionKind } from "../../../lib/types";
import { useSessions } from "../_logic/useSessions";

const KIND_OPTIONS: { value: TraceSessionKind; label: string }[] = [
  { value: "CHAT", label: "Chat" },
  { value: "HINT", label: "Hint" },
  { value: "SOLUTION", label: "Solution" },
  { value: "EVAL", label: "Eval" },
];

const KIND_COLORS: Record<TraceSessionKind, string> = {
  CHAT: "blue",
  HINT: "gold",
  SOLUTION: "purple",
  EVAL: "green",
};

// One row per logical interaction (a chat turn, a hint/solution request, or
// an eval case run) — clicking through to the detail page shows its full
// span/score waterfall (ADR 0008's "Traces" view).
export default function SessionsTab() {
  const navigate = useNavigate();
  const { items, hasMore, loading, error, offset, filters, setKindFilter, nextPage, prevPage } =
    useSessions();

  const columns: ColumnsType<SessionSummary> = [
    {
      title: "Kind",
      dataIndex: "kind",
      width: 110,
      render: (kind: TraceSessionKind) => <Tag color={KIND_COLORS[kind]}>{kind}</Tag>,
    },
    {
      title: "Started",
      dataIndex: "started_at",
      width: 180,
      render: (value: string) => new Date(value).toLocaleString(),
    },
    {
      title: "Spans",
      dataIndex: "span_count",
      width: 80,
    },
    {
      title: "Cost",
      dataIndex: "total_cost_usd",
      width: 100,
      render: (value: number | null) => (value == null ? "—" : `$${value.toFixed(4)}`),
    },
    {
      title: "Tokens",
      dataIndex: "total_tokens",
      width: 100,
      render: (value: number | null) => value ?? "—",
    },
    {
      title: "Thread",
      dataIndex: "thread_id",
      ellipsis: true,
      render: (value: string | null) =>
        value || <Typography.Text type="secondary">—</Typography.Text>,
    },
    {
      title: "User",
      dataIndex: "user_id",
      width: 80,
      render: (value: number | null) => value ?? "—",
    },
  ];

  return (
    <Flex vertical gap={16}>
      <Flex gap={12} wrap="wrap">
        <Select
          allowClear
          placeholder="Filter by kind"
          style={{ minWidth: 180 }}
          value={filters.kind ?? undefined}
          options={KIND_OPTIONS}
          onChange={(value) => setKindFilter((value as TraceSessionKind) ?? null)}
        />
      </Flex>

      {error && <Alert type="error" message={error} showIcon />}

      <Table<SessionSummary>
        rowKey="id"
        loading={loading}
        columns={columns}
        dataSource={items}
        pagination={false}
        onRow={(record) => ({
          onClick: () => navigate(`/admin/sessions/${record.id}`),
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
