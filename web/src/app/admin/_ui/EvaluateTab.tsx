import { useState } from "react";
import {
  Alert,
  Button,
  Descriptions,
  Flex,
  Modal,
  Select,
  Spin,
  Table,
  Tag,
  Typography,
} from "antd";
import type { ColumnsType } from "antd/es/table";
import type {
  EvalCaseResultSummary,
  EvalRunDetail,
  EvalRunStatus,
  EvalRunSummary,
} from "../../../lib/types";
import { useEvalSuites } from "../_logic/useEvalSuites";
import { fetchEvalRunDetail, useEvalRuns } from "../_logic/useEvalRuns";

const RUN_STATUS_COLORS: Record<EvalRunStatus, string> = {
  RUNNING: "gold",
  DONE: "green",
  ERROR: "red",
};

// Suite list -> pick a model-under-test (+ optional judge model) -> Run ->
// results with per-criterion means and a per-case pass/fail drill-down
// (ADR 0008's "Evaluate" tab — running the golden set from the dashboard is
// the capability Langfuse couldn't give us).
export default function EvaluateTab() {
  const { suites, models, loading: suitesLoading, error: suitesError } = useEvalSuites();
  const {
    items: runs,
    hasMore,
    loading: runsLoading,
    error: runsError,
    triggering,
    offset,
    trigger,
    nextPage,
    prevPage,
  } = useEvalRuns();

  const [suiteId, setSuiteId] = useState<string | null>(null);
  const [model, setModel] = useState<string | null>(null);
  const [judgeModel, setJudgeModel] = useState<string | null>(null);
  const [openRun, setOpenRun] = useState<EvalRunDetail | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState<string | null>(null);

  async function handleRun() {
    if (!suiteId) return;
    await trigger({ suite_id: suiteId, model: model || null, judge_model: judgeModel || null });
  }

  async function openRunDetail(runId: string) {
    setDetailLoading(true);
    setDetailError(null);
    try {
      setOpenRun(await fetchEvalRunDetail(runId));
    } catch (err) {
      setDetailError(String(err));
    } finally {
      setDetailLoading(false);
    }
  }

  const runColumns: ColumnsType<EvalRunSummary> = [
    {
      title: "Status",
      dataIndex: "status",
      width: 110,
      render: (status: EvalRunStatus) => <Tag color={RUN_STATUS_COLORS[status]}>{status}</Tag>,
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
      title: "Passed",
      key: "passed",
      width: 100,
      render: (_: unknown, run: EvalRunSummary) =>
        run.total_count == null ? "—" : `${run.passed_count}/${run.total_count}`,
    },
    {
      title: "Started",
      dataIndex: "started_at",
      width: 180,
      render: (value: string) => new Date(value).toLocaleString(),
    },
  ];

  const resultColumns: ColumnsType<EvalCaseResultSummary> = [
    {
      title: "Passed",
      dataIndex: "passed",
      width: 90,
      render: (passed: boolean) => <Tag color={passed ? "green" : "red"}>{passed ? "PASS" : "FAIL"}</Tag>,
    },
    { title: "Case", dataIndex: "case_id", ellipsis: true },
    {
      title: "Served by",
      key: "served_by",
      ellipsis: true,
      render: (_: unknown, r: EvalCaseResultSummary) =>
        r.provider && r.model ? `${r.provider}:${r.model}` : "—",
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
    <Flex vertical gap={16}>
      <Typography.Title level={3} style={{ margin: 0 }}>
        Evaluations
      </Typography.Title>

      <Typography.Title level={5} style={{ margin: 0 }}>
        Run a suite
      </Typography.Title>
      {suitesError && <Alert type="error" message={suitesError} showIcon />}
      <Flex gap={12} wrap="wrap" align="center">
        <Select
          placeholder="Suite"
          style={{ minWidth: 220 }}
          loading={suitesLoading}
          value={suiteId ?? undefined}
          options={suites.map((s) => ({ value: s.id, label: s.name }))}
          onChange={(value) => setSuiteId(value)}
        />
        <Select
          allowClear
          showSearch
          placeholder="Model under test (optional — settings-driven if unset)"
          style={{ minWidth: 320 }}
          value={model ?? undefined}
          options={models.map((m) => ({ value: m, label: m }))}
          onChange={(value) => setModel((value as string) ?? null)}
        />
        <Select
          allowClear
          showSearch
          placeholder="Judge model (optional)"
          style={{ minWidth: 260 }}
          value={judgeModel ?? undefined}
          options={models.map((m) => ({ value: m, label: m }))}
          onChange={(value) => setJudgeModel((value as string) ?? null)}
        />
        <Button type="primary" disabled={!suiteId} loading={triggering} onClick={handleRun}>
          Run
        </Button>
      </Flex>

      <Typography.Title level={5} style={{ margin: 0 }}>
        Recent runs
      </Typography.Title>
      {runsError && <Alert type="error" message={runsError} showIcon />}
      <Table<EvalRunSummary>
        rowKey="id"
        loading={runsLoading}
        columns={runColumns}
        dataSource={runs}
        pagination={false}
        onRow={(record) => ({
          onClick: () => openRunDetail(record.id),
          style: { cursor: "pointer" },
        })}
      />
      <Flex gap={8} justify="flex-end">
        <Button disabled={offset === 0 || runsLoading} onClick={prevPage}>
          Previous
        </Button>
        <Button disabled={!hasMore || runsLoading} onClick={nextPage}>
          Next
        </Button>
      </Flex>

      <Modal
        open={openRun !== null || detailLoading}
        onCancel={() => setOpenRun(null)}
        footer={null}
        width={800}
        title="Run detail"
      >
        {detailLoading && (
          <Flex align="center" justify="center" style={{ minHeight: 200 }}>
            <Spin size="large" />
          </Flex>
        )}
        {detailError && <Alert type="error" message={detailError} showIcon />}
        {openRun && !detailLoading && (
          <Flex vertical gap={16}>
            <Descriptions bordered column={2} size="small">
              <Descriptions.Item label="Status">
                <Tag color={RUN_STATUS_COLORS[openRun.status]}>{openRun.status}</Tag>
              </Descriptions.Item>
              <Descriptions.Item label="Passed">
                {openRun.total_count == null
                  ? "—"
                  : `${openRun.passed_count}/${openRun.total_count}`}
              </Descriptions.Item>
              <Descriptions.Item label="Model">{openRun.model || "settings-driven"}</Descriptions.Item>
              <Descriptions.Item label="Judge">
                {openRun.judge_model || "settings-driven"}
              </Descriptions.Item>
            </Descriptions>

            {Object.keys(openRun.criterion_means).length > 0 && (
              <Descriptions bordered column={1} size="small" title="Per-criterion mean">
                {Object.entries(openRun.criterion_means).map(([criterion, mean]) => (
                  <Descriptions.Item key={criterion} label={criterion}>
                    {mean.toFixed(2)}
                  </Descriptions.Item>
                ))}
              </Descriptions>
            )}

            <Table<EvalCaseResultSummary>
              rowKey="id"
              size="small"
              columns={resultColumns}
              dataSource={openRun.results}
              pagination={false}
            />
          </Flex>
        )}
      </Modal>
    </Flex>
  );
}
