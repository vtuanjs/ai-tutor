import { Alert, Descriptions, Drawer, Flex, Spin, Table, Tag, Typography } from "antd";
import type { ColumnsType } from "antd/es/table";
import type { ScoreSummary, SpanSummary } from "../../../lib/types";
import { useSessionDetail } from "../_logic/useSessionDetail";
import { splitSpanAttributes } from "../_logic/spanAttributes";

const SPAN_KIND_COLORS: Record<string, string> = {
  GATEWAY_CALL: "geekblue",
  MODEL_ATTEMPT: "blue",
  FLOW_METHOD: "purple",
  TOOL: "gold",
  CACHE_HIT: "green",
};

interface SpanNode extends SpanSummary {
  depth: number;
}

// Reconstructs the parent/child span tree within one trace and flattens it
// to preorder (root, then each subtree) so it can render as an indented
// table — matching Langfuse's trace waterfall. `id`/`parent_id` are both
// OTel's own span-id space (see `TraceSpan`'s docstring), so a child's
// `parent_id` matches directly against another row's `id`.
function flattenTree(spans: SpanSummary[]): SpanNode[] {
  const byId = new Map<string, SpanSummary>();
  for (const span of spans) {
    byId.set(span.id, span);
  }
  const childrenOf = new Map<string, SpanSummary[]>();
  const roots: SpanSummary[] = [];
  for (const span of spans) {
    const parent = span.parent_id ? byId.get(span.parent_id) : undefined;
    if (parent) {
      const bucket = childrenOf.get(parent.id) ?? [];
      bucket.push(span);
      childrenOf.set(parent.id, bucket);
    } else {
      roots.push(span);
    }
  }
  const byStart = (a: SpanSummary, b: SpanSummary) =>
    new Date(a.started_at).getTime() - new Date(b.started_at).getTime();

  const out: SpanNode[] = [];
  function visit(span: SpanSummary, depth: number) {
    out.push({ ...span, depth });
    const children = (childrenOf.get(span.id) ?? []).sort(byStart);
    for (const child of children) visit(child, depth + 1);
  }
  roots.sort(byStart).forEach((root) => visit(root, 0));
  return out;
}

// Side-panel "peek" for one full trace (a `TraceSession`'s span/score
// waterfall) — opened from the Sessions detail page (per-trace) or from
// SpanDrawer's "Open full trace" link, without ever leaving the page it was
// opened from.
export default function TraceDrawer({
  sessionId,
  open,
  onClose,
}: {
  sessionId: string | null;
  open: boolean;
  onClose: () => void;
}) {
  const { detail, loading, error } = useSessionDetail(sessionId);
  const nodes = detail ? flattenTree(detail.spans) : [];

  const spanColumns: ColumnsType<SpanNode> = [
    {
      title: "Kind",
      dataIndex: "kind",
      width: 130,
      render: (kind: string) => <Tag color={SPAN_KIND_COLORS[kind] ?? "default"}>{kind}</Tag>,
    },
    {
      title: "Name",
      dataIndex: "name",
      ellipsis: true,
      render: (name: string, span: SpanNode) => (
        <span style={{ paddingLeft: span.depth * 20 }}>
          {span.depth > 0 && "↳ "}
          {name}
        </span>
      ),
    },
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
      width: 110,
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
      width: 90,
      render: (value: number | null) => (value == null ? "—" : `${Math.round(value)}ms`),
    },
    {
      title: "Cost",
      dataIndex: "cost_usd",
      width: 90,
      render: (value: number | null) => (value == null ? "—" : `$${value.toFixed(4)}`),
    },
  ];

  const scoreColumns: ColumnsType<ScoreSummary> = [
    { title: "Name", dataIndex: "name", width: 180 },
    { title: "Type", dataIndex: "data_type", width: 110 },
    {
      title: "Value",
      key: "value",
      render: (_: unknown, score: ScoreSummary) => score.value_num ?? score.value_str ?? "—",
    },
  ];

  return (
    <Drawer title="Trace" open={open} onClose={onClose} width={800}>
      {loading && (
        <Flex align="center" justify="center" style={{ minHeight: 300 }}>
          <Spin size="large" />
        </Flex>
      )}
      {error && <Alert type="error" message={error} showIcon />}
      {detail && !loading && (
        <Flex vertical gap={16}>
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
            <Descriptions.Item label="Spans">{detail.span_count}</Descriptions.Item>
            <Descriptions.Item label="Cost">
              {detail.total_cost_usd == null ? "—" : `$${detail.total_cost_usd.toFixed(4)}`}
            </Descriptions.Item>
            <Descriptions.Item label="Tokens">{detail.total_tokens ?? "—"}</Descriptions.Item>
          </Descriptions>

          <Typography.Title level={5} style={{ margin: 0 }}>
            Spans ({nodes.length})
          </Typography.Title>
          <Table<SpanNode>
            rowKey="id"
            size="small"
            columns={spanColumns}
            dataSource={nodes}
            pagination={false}
            expandable={{
              rowExpandable: (span) => Object.keys(span.attributes).length > 0,
              expandedRowRender: (span) => {
                const { input, output, metadata, rest } = splitSpanAttributes(span.attributes);
                return (
                  <Flex vertical gap={8}>
                    {input !== undefined && (
                      <div>
                        <Typography.Text type="secondary">Input</Typography.Text>
                        <pre style={{ whiteSpace: "pre-wrap", margin: 0 }}>{String(input)}</pre>
                      </div>
                    )}
                    {output !== undefined && (
                      <div>
                        <Typography.Text type="secondary">Output</Typography.Text>
                        <pre style={{ whiteSpace: "pre-wrap", margin: 0 }}>{String(output)}</pre>
                      </div>
                    )}
                    {Object.keys(metadata).length > 0 && (
                      <div>
                        <Typography.Text type="secondary">Metadata</Typography.Text>
                        <Descriptions
                          bordered
                          size="small"
                          column={1}
                          style={{ marginTop: 4 }}
                          items={Object.entries(metadata).map(([key, value]) => ({
                            key,
                            label: key,
                            children: value,
                          }))}
                        />
                      </div>
                    )}
                    {Object.keys(rest).length > 0 && (
                      <div>
                        <Typography.Text type="secondary">Attributes</Typography.Text>
                        <pre style={{ whiteSpace: "pre-wrap", margin: 0 }}>
                          {JSON.stringify(rest, null, 2)}
                        </pre>
                      </div>
                    )}
                  </Flex>
                );
              },
            }}
          />

          <Typography.Title level={5} style={{ margin: 0 }}>
            Scores ({detail.scores.length})
          </Typography.Title>
          <Table<ScoreSummary>
            rowKey="id"
            size="small"
            columns={scoreColumns}
            dataSource={detail.scores}
            pagination={false}
          />
        </Flex>
      )}
    </Drawer>
  );
}
