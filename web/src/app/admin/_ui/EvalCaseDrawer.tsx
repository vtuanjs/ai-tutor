import { useEffect, useState } from "react";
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
  onClose,
  onOpenTrace,
}: {
  suiteId: string | null;
  caseId: string | null;
  onClose: () => void;
  onOpenTrace: (sessionId: string) => void;
}) {
  const { detail, loading, error, reload } = useEvalCaseHistory(suiteId, caseId);
  const { triggering, error: triggerError, trigger } = useEvalTrigger();

  // A just-triggered run has no `EvalCaseResult` row yet (written only once
  // it finishes — see `runner.persist_run_results`), so it can't appear in
  // `detail.entries`. Track "a run is in flight" locally instead, keyed off
  // whether the latest run id changes once the background run completes.
  const [runningSince, setRunningSince] = useState<string | null>(null);
  const latestRunId = detail?.entries[0]?.run_id ?? null;

  // Reset when switching cases so a stale "Running" tag from the previous
  // case doesn't linger.
  useEffect(() => {
    setRunningSince(null);
  }, [caseId]);

  useEffect(() => {
    if (runningSince === null) return;
    if (latestRunId !== null && latestRunId !== runningSince) {
      setRunningSince(null);
      return;
    }
    const timer = setInterval(reload, POLL_INTERVAL_MS);
    return () => clearInterval(timer);
  }, [runningSince, latestRunId, reload]);

  async function handleRun() {
    if (!suiteId || !caseId) return;
    const priorRunId = latestRunId;
    const ok = await trigger({
      suite_id: suiteId,
      model: null,
      judge_model: null,
      case_ids: [caseId],
    });
    if (ok) {
      setRunningSince(priorRunId ?? "");
      await reload();
    }
  }

  const statusTag = runningSince !== null ? (
    <Tag color={RUN_STATUS_COLORS.RUNNING}>RUNNING</Tag>
  ) : detail?.entries[0] ? (
    <Tag color={detail.entries[0].passed ? "green" : "red"}>
      {detail.entries[0].passed ? "PASSED" : "FAILED"}
    </Tag>
  ) : (
    <Tag>NEVER RUN</Tag>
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
      render: (passed: boolean) => (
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
