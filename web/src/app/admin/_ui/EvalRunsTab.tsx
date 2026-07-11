import { useState } from "react";
import { ReloadOutlined } from "@ant-design/icons";
import { Alert, Button, Flex, Tag, Tooltip, Typography } from "antd";
import type { ColumnsType } from "antd/es/table";
import BaseTable from "../../../components/common/BaseTable";
import type { EvalRunStatus, EvalRunSummary } from "../../../lib/types";
import { useEvalRuns } from "../_logic/useEvalRuns";
import EvalRunDrawer from "./EvalRunDrawer";
import TraceDrawer from "./TraceDrawer";

const RUN_STATUS_COLORS: Record<EvalRunStatus, string> = {
  RUNNING: "gold",
  DONE: "green",
  ERROR: "red",
};

// Pass/fail verdict for the whole run, derived from passed_count/total_count
// — distinct from Status (RUNNING/DONE/ERROR, the run's lifecycle) and from
// the raw "3/5" Passed count, so a scan down the column answers "did this run
// come out clean" without doing the division in your head.
function ResultTag({ run }: { run: EvalRunSummary }) {
  if (run.passed_count == null || run.total_count == null) {
    return <Typography.Text type="secondary">—</Typography.Text>;
  }
  if (run.total_count === 0) return <Typography.Text type="secondary">—</Typography.Text>;
  if (run.passed_count === run.total_count) return <Tag color="green">PASS</Tag>;
  if (run.passed_count === 0) return <Tag color="red">FAIL</Tag>;
  return <Tag color="gold">PARTIAL</Tag>;
}

// Truncated monospace id with the full value on hover + a copy icon — plain
// `ellipsis: true` only shows a native title tooltip on raw-text columns, and
// a bare `code` tag left the full 26-char ULID crowding out every other
// column (see the original unstyled table). Mirrors TraceDrawer's
// EllipsisCell, scoped to id-shaped values.
function IdCell({ value }: { value: string }) {
  return (
    <Tooltip title={value} placement="topLeft">
      <Typography.Text code copyable={{ text: value }} style={{ whiteSpace: "nowrap" }}>
        {value.length > 12 ? `${value.slice(0, 12)}…` : value}
      </Typography.Text>
    </Tooltip>
  );
}

// `case_ids` is `null` for a whole-suite run, one id for a single-case run
// (e.g. "solution-grade8-quadratic-factoring-only" — the common case, since
// most triggers narrow to one case) or several for a hand-picked subset.
// Case ids are human-readable slugs, not ULIDs, so they're shown in full
// rather than truncated; only the "+N more" overflow needs a tooltip.
function CaseCell({ caseIds }: { caseIds: string[] | null }) {
  if (!caseIds || caseIds.length === 0) {
    return <Typography.Text type="secondary">Whole suite</Typography.Text>;
  }
  const [first, ...rest] = caseIds;
  return (
    <Flex vertical gap={0}>
      <Typography.Text code copyable={{ text: first }}>
        {first}
      </Typography.Text>
      {rest.length > 0 && (
        <Tooltip title={rest.join(", ")}>
          <Typography.Text type="secondary" style={{ fontSize: 12 }}>
            +{rest.length} more
          </Typography.Text>
        </Tooltip>
      )}
    </Flex>
  );
}

// Run-level rollup for the Evaluation section (Langfuse's "Experiment runs").
// One row per triggered eval run (ai_tutor.api.admin.list_eval_runs); clicking
// a row opens EvalRunDrawer for the case-by-case breakdown, which in turn can
// hand off to TraceDrawer for a single case's session — same peek-not-navigate
// chain TracingTab uses (SpanDrawer -> TraceDrawer).
export default function EvalRunsTab() {
  const { items, hasMore, loading, error, offset, pageSize, goToPage, reload } = useEvalRuns();
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [traceSessionId, setTraceSessionId] = useState<string | null>(null);

  const columns: ColumnsType<EvalRunSummary> = [
    {
      title: "ID",
      dataIndex: "id",
      width: 140,
      render: (value: string) => <IdCell value={value} />,
    },
    {
      title: "Case",
      dataIndex: "case_ids",
      width: 260,
      ellipsis: true,
      render: (value: string[] | null) => <CaseCell caseIds={value} />,
    },
    {
      title: "Status",
      dataIndex: "status",
      width: 110,
      render: (status: EvalRunStatus) => <Tag color={RUN_STATUS_COLORS[status]}>{status}</Tag>,
    },
    {
      title: "Result",
      key: "result",
      width: 100,
      render: (_: unknown, run: EvalRunSummary) => <ResultTag run={run} />,
    },
    {
      title: "Model",
      dataIndex: "model",
      width: 200,
      ellipsis: true,
      render: (value: string | null) =>
        value || <Typography.Text type="secondary">—</Typography.Text>,
    },
    {
      title: "Judge model",
      dataIndex: "judge_model",
      width: 200,
      ellipsis: true,
      render: (value: string | null) =>
        value || <Typography.Text type="secondary">—</Typography.Text>,
    },
    {
      title: "Passed",
      key: "passed",
      width: 90,
      align: "right",
      render: (_: unknown, run: EvalRunSummary) =>
        run.passed_count == null || run.total_count == null ? (
          <Typography.Text type="secondary">—</Typography.Text>
        ) : (
          <Typography.Text strong={run.passed_count === run.total_count}>
            {run.passed_count}/{run.total_count}
          </Typography.Text>
        ),
    },
    {
      title: "Started",
      dataIndex: "started_at",
      width: 170,
      render: (value: string) => new Date(value).toLocaleString(),
    },
    {
      title: "Ended",
      dataIndex: "ended_at",
      width: 170,
      render: (value: string | null) => (value ? new Date(value).toLocaleString() : "—"),
    },
  ];

  return (
    <Flex vertical gap={16}>
      <Flex align="center" justify="space-between">
        <Typography.Title level={3} style={{ margin: 0 }}>
          Runs
        </Typography.Title>
        <Button icon={<ReloadOutlined />} onClick={reload} loading={loading}>
          Refresh
        </Button>
      </Flex>

      {error && <Alert type="error" message={error} showIcon />}

      <BaseTable<EvalRunSummary>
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
          onClick: () => setSelectedRunId(record.id),
          style: { cursor: "pointer" },
        })}
      />

      <EvalRunDrawer
        runId={selectedRunId}
        open={selectedRunId !== null}
        onClose={() => setSelectedRunId(null)}
        onOpenTrace={(sessionId) => {
          setSelectedRunId(null);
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
