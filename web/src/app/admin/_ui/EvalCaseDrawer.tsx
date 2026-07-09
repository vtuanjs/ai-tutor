import { Alert, Drawer, Flex, Spin, Tag, Typography } from "antd";
import type { ColumnsType } from "antd/es/table";
import BaseTable from "../../../components/common/BaseTable";
import type { EvalCaseHistoryEntry, EvalRunStatus } from "../../../lib/types";
import { useEvalCaseHistory } from "../_logic/useEvalCaseHistory";

const RUN_STATUS_COLORS: Record<EvalRunStatus, string> = {
  RUNNING: "gold",
  DONE: "green",
  ERROR: "red",
};

// One test case's full run history across every run of its suite — opened
// from a row click in EvaluateTab's test-case-first list (list-drives-drawer
// pattern, mirroring TraceDrawer, minus the resize machinery that's out of
// scope here).
export default function EvalCaseDrawer({
  suiteId,
  caseId,
  onClose,
}: {
  suiteId: string | null;
  caseId: string | null;
  onClose: () => void;
}) {
  const { detail, loading, error } = useEvalCaseHistory(suiteId, caseId);

  const columns: ColumnsType<EvalCaseHistoryEntry> = [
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
      ellipsis: true,
      render: (value: string | null) => value || "settings-driven",
    },
    {
      title: "Judge",
      dataIndex: "judge_model",
      ellipsis: true,
      render: (value: string | null) => value || "settings-driven",
    },
    {
      title: "Scores",
      key: "scores",
      render: (_: unknown, entry: EvalCaseHistoryEntry) =>
        Object.entries(entry.scores).map(([criterion, value]) => (
          <Tag key={criterion}>{`${criterion}: ${value.toFixed(2)}`}</Tag>
        )),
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
      ellipsis: true,
      render: (value: string | null) =>
        value || <Typography.Text type="secondary">—</Typography.Text>,
    },
  ];

  return (
    <Drawer
      open={caseId !== null}
      onClose={onClose}
      width={800}
      title={caseId ? `History — ${caseId}` : "History"}
    >
      {loading && (
        <Flex align="center" justify="center" style={{ minHeight: 200 }}>
          <Spin size="large" />
        </Flex>
      )}
      {error && <Alert type="error" message={error} showIcon />}
      {detail && !loading && (
        <BaseTable<EvalCaseHistoryEntry>
          rowKey="run_id"
          size="small"
          columns={columns}
          dataSource={detail.entries}
        />
      )}
    </Drawer>
  );
}
