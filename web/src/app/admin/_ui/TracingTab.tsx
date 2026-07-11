import { useState } from "react";
import { ReloadOutlined } from "@ant-design/icons";
import { Alert, Button, Flex, Select, Tag, Typography } from "antd";
import type { ColumnsType } from "antd/es/table";
import BaseTable from "../../../components/common/BaseTable";
import type { SpanSummary } from "../../../lib/types";
import { type SpanKindFilter, useSpans } from "../_logic/useSpans";
import SpanDrawer from "./SpanDrawer";
import TraceDrawer from "./TraceDrawer";

const KIND_OPTIONS: { value: SpanKindFilter; label: string }[] = [
  { value: "FLOW_METHOD", label: "Flow method" },
  { value: "TOOL", label: "Tool" },
  { value: "TOOL_DOMAIN", label: "Tool domain" },
  { value: "MODEL_ATTEMPT", label: "Model attempt" },
  { value: "GATEWAY_CALL", label: "Gateway call" },
  { value: "KV_CACHE_HIT", label: "KV cache hit" },
  { value: "SEMANTIC_CACHE_HIT", label: "Semantic cache hit" },
  { value: "AI_TOOL_DOMAIN_EXEMPLARS", label: "Tool domain exemplars" },
  { value: "AI_TOOL_EXEMPLARS", label: "Tool exemplars" },
  { value: "FEW_SHOT_EXEMPLARS", label: "Few-shot exemplars" },
];

const SPAN_KIND_COLORS: Record<string, string> = {
  GATEWAY_CALL: "geekblue",
  MODEL_ATTEMPT: "blue",
  FLOW_METHOD: "purple",
  TOOL: "gold",
  TOOL_DOMAIN: "orange",
  KV_CACHE_HIT: "green",
  SEMANTIC_CACHE_HIT: "cyan",
  AI_TOOL_DOMAIN_EXEMPLARS: "magenta",
  AI_TOOL_EXEMPLARS: "volcano",
  FEW_SHOT_EXEMPLARS: "lime",
};

function preview(value: unknown): string {
  if (value == null) return "—";
  const text = String(value);
  return text.length > 60 ? `${text.slice(0, 60)}…` : text;
}

// Flat, cross-session observation list — Langfuse's "Tracing" table. One row
// per span (not per trace); clicking a row opens a Drawer (SpanDrawer) with
// its full input/output, same peek-not-navigate UX Langfuse uses.
export default function TracingTab() {
  const {
    items,
    hasMore,
    loading,
    error,
    offset,
    pageSize,
    filters,
    setKindFilter,
    goToPage,
    reload,
  } = useSpans();
  const [selectedSpan, setSelectedSpan] = useState<SpanSummary | null>(null);
  const [traceSessionId, setTraceSessionId] = useState<string | null>(null);

  const columns: ColumnsType<SpanSummary> = [
    {
      title: "Type",
      dataIndex: "kind",
      width: 130,
      render: (kind: string) => <Tag color={SPAN_KIND_COLORS[kind] ?? "default"}>{kind}</Tag>,
    },
    {
      title: "Started",
      dataIndex: "started_at",
      width: 170,
      render: (value: string) => new Date(value).toLocaleString(),
    },
    { title: "Name", dataIndex: "name", width: 150, ellipsis: true },
    {
      title: "Input",
      key: "input",
      ellipsis: true,
      render: (_: unknown, span: SpanSummary) => preview(span.attributes.input),
    },
    {
      title: "Output",
      key: "output",
      ellipsis: true,
      render: (_: unknown, span: SpanSummary) => preview(span.attributes.output),
    },
    {
      title: "Thread ID",
      dataIndex: "thread_id",
      width: 130,
      ellipsis: true,
      render: (value: string | null) =>
        value ? (
          <Typography.Text code>{value}</Typography.Text>
        ) : (
          <Typography.Text type="secondary">—</Typography.Text>
        ),
    },
    {
      title: "Session ID",
      dataIndex: "session_id",
      width: 130,
      ellipsis: true,
      render: (value: string) => <Typography.Text code>{value}</Typography.Text>,
    },
    {
      title: "Latency",
      dataIndex: "duration_ms",
      width: 90,
      render: (value: number | null) => (value == null ? "—" : `${Math.round(value)}ms`),
    },
    {
      title: "Cost",
      dataIndex: "cost_usd",
      width: 90,
      render: (value: number | null) => (value == null ? "—" : `$${value.toFixed(4)}`),
    },
    {
      title: "Model",
      dataIndex: "model_id",
      width: 160,
      ellipsis: true,
      render: (value: string | null) =>
        value || <Typography.Text type="secondary">—</Typography.Text>,
    },
  ];

  return (
    <Flex vertical gap={16}>
      <Flex align="center" justify="space-between">
        <Typography.Title level={3} style={{ margin: 0 }}>
          Tracing
        </Typography.Title>
        <Button icon={<ReloadOutlined />} onClick={reload} loading={loading}>
          Refresh
        </Button>
      </Flex>

      <Flex gap={12} wrap="wrap">
        <Select
          allowClear
          placeholder="Filter by type"
          style={{ minWidth: 200 }}
          value={filters.kind ?? undefined}
          options={KIND_OPTIONS}
          onChange={(value) => setKindFilter((value as SpanKindFilter) ?? null)}
        />
      </Flex>

      {error && <Alert type="error" message={error} showIcon />}

      <BaseTable<SpanSummary>
        rowKey="id"
        loading={loading}
        columns={columns}
        dataSource={items}
        paging={{
          offset,
          pageSize,
          hasMore,
          itemCount: items.length,
          onPageChange: goToPage,
        }}
        onRow={(record) => ({
          onClick: () => setSelectedSpan(record),
          style: { cursor: "pointer" },
        })}
      />

      <SpanDrawer
        span={selectedSpan}
        open={selectedSpan !== null}
        onClose={() => setSelectedSpan(null)}
        onOpenTrace={(sessionId) => {
          setSelectedSpan(null);
          setTraceSessionId(sessionId);
        }}
      />
      <TraceDrawer
        sessionId={traceSessionId}
        open={traceSessionId !== null}
        onClose={() => setTraceSessionId(null)}
      />
    </Flex>
  );
}
