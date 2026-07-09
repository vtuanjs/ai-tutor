import { useEffect } from "react";
import { Alert, Button, Drawer, Flex, Spin, Tag, Typography } from "antd";
import type { ColumnsType } from "antd/es/table";
import BaseTable from "../../../components/common/BaseTable";
import type { EvalCaseHistoryEntry, EvalRunStatus } from "../../../lib/types";
import { useEvalCaseHistory } from "../_logic/useEvalCaseHistory";
import { useEvalTrigger } from "../_logic/useEvalTrigger";

const RUN_STATUS_COLORS: Record<EvalRunStatus, string> = {
  RUNNING: "gold",
  DONE: "green",
  ERROR: "red",
};

const POLL_INTERVAL_MS = 3000;

// One test case's full run history across every run of its suite — opened
// from a row click in EvaluateTab's test-case-first list (list-drives-drawer
// pattern, mirroring TraceDrawer, minus the resize machinery that's out of
// scope here).
export default function EvalCaseDrawer({
  suiteId,
  caseId,
  paused = false,
  onClose,
  onOpenTrace,
}: {
  suiteId: string | null;
  caseId: string | null;
  // True while a drawer above this one (e.g. TraceDrawer) is open on top of
  // it — this drawer is no longer the thing on screen, so it should stop
  // polling in the background rather than racing the drawer above it.
  paused?: boolean;
  onClose: () => void;
  onOpenTrace: (sessionId: string) => void;
}) {
  const { detail, loading, error, reload } = useEvalCaseHistory(suiteId, caseId, !paused);
  const { triggering, error: triggerError, trigger } = useEvalTrigger();

  // The backend now creates the EvalRun row (status=RUNNING) synchronously
  // when a run is triggered, and `history_for_case` surfaces it as a pending
  // entry (result=null) even before any case has scored — so a just-
  // triggered run shows up as a real new row immediately, no client-side
  // tracking needed. Poll only while that's actually still true server-side,
  // and only while this drawer isn't paused behind another one.
  const isRunning =
    !paused && (detail?.entries.some((entry) => entry.run_status === "RUNNING") ?? false);

  useEffect(() => {
    if (!isRunning) return;
    const timer = setInterval(reload, POLL_INTERVAL_MS);
    return () => clearInterval(timer);
  }, [isRunning, reload]);

  async function handleRun() {
    if (!suiteId || !caseId) return;
    const ok = await trigger({
      suite_id: suiteId,
      model: null,
      judge_model: null,
      case_ids: [caseId],
    });
    if (ok) {
      await reload();
    }
  }

  const latestEntry = detail?.entries[0] ?? null;
  const statusTag =
    latestEntry === null ? (
      <Tag>NEVER RUN</Tag>
    ) : latestEntry.run_status === "RUNNING" ? (
      <Tag color={RUN_STATUS_COLORS.RUNNING}>RUNNING</Tag>
    ) : (
      <Tag color={latestEntry.passed ? "green" : "red"}>
        {latestEntry.passed ? "PASSED" : "FAILED"}
      </Tag>
    );

  const columns: ColumnsType<EvalCaseHistoryEntry> = [
    {
      title: "Run",
      dataIndex: "run_id",
      width: 140,
      render: (runId: string) => (
        <Typography.Text copyable={{ text: runId }} style={{ fontFamily: "monospace", fontSize: 12 }}>
          {runId.slice(0, 8)}…
        </Typography.Text>
      ),
    },
    {
      title: "Run status",
      dataIndex: "run_status",
      width: 110,
      render: (s: EvalRunStatus) => <Tag color={RUN_STATUS_COLORS[s]}>{s}</Tag>,
    },
    {
      title: "Result",
      dataIndex: "passed",
      width: 90,
      render: (passed: boolean | null) =>
        passed === null ? (
          <Tag color={RUN_STATUS_COLORS.RUNNING}>RUNNING</Tag>
        ) : (
          <Tag color={passed ? "green" : "red"}>{passed ? "PASS" : "FAIL"}</Tag>
        ),
    },
    {
      title: "Started",
      dataIndex: "started_at",
      width: 170,
      render: (value: string) => new Date(value).toLocaleString(),
    },
    {
      title: "Model",
      dataIndex: "model",
      width: 160,
      ellipsis: true,
      render: (value: string | null) => value || "settings-driven",
    },
    {
      title: "Judge",
      dataIndex: "judge_model",
      width: 160,
      ellipsis: true,
      render: (value: string | null) => value || "settings-driven",
    },
    {
      title: "Scores",
      key: "scores",
      width: 260,
      render: (_: unknown, entry: EvalCaseHistoryEntry) => (
        <Flex wrap="wrap" gap={4}>
          {Object.entries(entry.scores).map(([criterion, value]) => (
            <Tag key={criterion}>{`${criterion}: ${value.toFixed(2)}`}</Tag>
          ))}
        </Flex>
      ),
    },
    {
      title: "Duration",
      dataIndex: "duration_ms",
      width: 100,
      render: (value: number | null) => (value == null ? "—" : `${Math.round(value)}ms`),
    },
    {
      title: "Notes",
      dataIndex: "notes",
      width: 200,
      ellipsis: true,
      render: (value: string | null) =>
        value || <Typography.Text type="secondary">—</Typography.Text>,
    },
    {
      title: "Session",
      dataIndex: "session_id",
      width: 140,
      render: (sessionId: string | null) =>
        sessionId ? (
          <Typography.Text
            copyable={{ text: sessionId }}
            style={{ fontFamily: "monospace", fontSize: 12 }}
          >
            {sessionId.slice(0, 8)}…
          </Typography.Text>
        ) : (
          <Typography.Text type="secondary">—</Typography.Text>
        ),
    },
    {
      title: "Trace",
      key: "trace",
      width: 90,
      fixed: "right",
      render: (_: unknown, entry: EvalCaseHistoryEntry) =>
        entry.session_id ? (
          <Button size="small" onClick={() => onOpenTrace(entry.session_id!)}>
            View
          </Button>
        ) : (
          <Typography.Text type="secondary">—</Typography.Text>
        ),
    },
  ];

  return (
    <Drawer
      open={caseId !== null}
      onClose={onClose}
      width={1100}
      title={
        caseId ? (
          <Flex align="center" gap={8}>
            <span>{`History — ${caseId}`}</span>
            {statusTag}
          </Flex>
        ) : (
          "History"
        )
      }
      extra={
        <Button type="primary" loading={triggering} onClick={handleRun}>
          Run
        </Button>
      }
    >
      {loading && (
        <Flex align="center" justify="center" style={{ minHeight: 200 }}>
          <Spin size="large" />
        </Flex>
      )}
      {error && <Alert type="error" message={error} showIcon />}
      {triggerError && <Alert type="error" message={triggerError} showIcon />}
      {detail && !loading && (
        <BaseTable<EvalCaseHistoryEntry>
          rowKey="run_id"
          size="small"
          columns={columns}
          dataSource={detail.entries}
          scroll={{ x: "max-content" }}
        />
      )}
    </Drawer>
  );
}
