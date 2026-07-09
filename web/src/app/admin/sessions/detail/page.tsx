import { Alert, Button, Descriptions, Flex, Spin, Table, Tag, Typography } from "antd";
import type { ColumnsType } from "antd/es/table";
import { useNavigate, useParams } from "react-router-dom";
import type { ScoreSummary, SpanSummary } from "../../../../lib/types";
import { useSessionDetail } from "../../_logic/useSessionDetail";

const SPAN_KIND_COLORS: Record<string, string> = {
  GATEWAY_CALL: "geekblue",
  MODEL_ATTEMPT: "blue",
  FLOW_METHOD: "purple",
  TOOL: "gold",
  CACHE_HIT: "green",
};

export default function SessionDetailPage() {
  const { id = "" } = useParams();
  const navigate = useNavigate();
  const { detail, loading, error } = useSessionDetail(id);

  if (loading) {
    return (
      <Flex align="center" justify="center" style={{ minHeight: "100vh" }}>
        <Spin size="large" />
      </Flex>
    );
  }

  if (!detail) {
    return (
      <Flex vertical gap={16} style={{ padding: 24, maxWidth: 1100, margin: "0 auto" }}>
        <Alert type="error" message={error || "Session not found"} showIcon />
        <Button onClick={() => navigate("/admin")}>Back to list</Button>
      </Flex>
    );
  }

  const spanColumns: ColumnsType<SpanSummary> = [
    {
      title: "Kind",
      dataIndex: "kind",
      width: 130,
      render: (kind: string) => <Tag color={SPAN_KIND_COLORS[kind] ?? "default"}>{kind}</Tag>,
    },
    { title: "Name", dataIndex: "name", ellipsis: true },
    {
      title: "Model",
      dataIndex: "model_id",
      ellipsis: true,
      render: (value: string | null) =>
        value || <Typography.Text type="secondary">—</Typography.Text>,
    },
    {
      title: "Outcome",
      dataIndex: "outcome",
      width: 130,
      render: (value: string | null) =>
        value ? (
          <Tag color={value === "success" ? "green" : "red"}>{value}</Tag>
        ) : (
          <Typography.Text type="secondary">—</Typography.Text>
        ),
    },
    {
      title: "Duration",
      dataIndex: "duration_ms",
      width: 100,
      render: (value: number | null) => (value == null ? "—" : `${Math.round(value)}ms`),
    },
    {
      title: "Cost",
      dataIndex: "cost_usd",
      width: 100,
      render: (value: number | null) => (value == null ? "—" : `$${value.toFixed(4)}`),
    },
    {
      title: "Tokens",
      key: "tokens",
      width: 120,
      render: (_: unknown, span: SpanSummary) =>
        span.input_tokens == null && span.output_tokens == null
          ? "—"
          : `${span.input_tokens ?? 0} / ${span.output_tokens ?? 0}`,
    },
    {
      title: "Started",
      dataIndex: "started_at",
      width: 180,
      render: (value: string) => new Date(value).toLocaleString(),
    },
  ];

  const scoreColumns: ColumnsType<ScoreSummary> = [
    { title: "Name", dataIndex: "name", width: 220 },
    { title: "Type", dataIndex: "data_type", width: 120 },
    {
      title: "Value",
      key: "value",
      render: (_: unknown, score: ScoreSummary) => score.value_num ?? score.value_str ?? "—",
    },
    {
      title: "Comment",
      dataIndex: "comment",
      ellipsis: true,
      render: (value: string | null) =>
        value || <Typography.Text type="secondary">—</Typography.Text>,
    },
  ];

  return (
    <Flex vertical gap={16} style={{ padding: 24, maxWidth: 1200, margin: "0 auto" }}>
      <Flex align="center" justify="space-between">
        <Typography.Title level={3} style={{ margin: 0 }}>
          Session
        </Typography.Title>
        <Button onClick={() => navigate("/admin")}>Back to list</Button>
      </Flex>

      <Descriptions bordered column={2} size="small">
        <Descriptions.Item label="Kind">{detail.kind}</Descriptions.Item>
        <Descriptions.Item label="Started">
          {new Date(detail.started_at).toLocaleString()}
        </Descriptions.Item>
        <Descriptions.Item label="Ended">
          {detail.ended_at ? new Date(detail.ended_at).toLocaleString() : "—"}
        </Descriptions.Item>
        <Descriptions.Item label="Thread">{detail.thread_id || "—"}</Descriptions.Item>
        <Descriptions.Item label="User">{detail.user_id ?? "—"}</Descriptions.Item>
        <Descriptions.Item label="Request">{detail.request_id || "—"}</Descriptions.Item>
        <Descriptions.Item label="Eval run">{detail.eval_run_id || "—"}</Descriptions.Item>
        <Descriptions.Item label="Span count">{detail.span_count}</Descriptions.Item>
      </Descriptions>

      <Typography.Title level={5}>Spans ({detail.spans.length})</Typography.Title>
      <Table<SpanSummary>
        rowKey="id"
        size="small"
        columns={spanColumns}
        dataSource={detail.spans}
        pagination={false}
      />

      <Typography.Title level={5}>Scores ({detail.scores.length})</Typography.Title>
      <Table<ScoreSummary>
        rowKey="id"
        size="small"
        columns={scoreColumns}
        dataSource={detail.scores}
        pagination={false}
      />
    </Flex>
  );
}
