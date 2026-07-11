import { useEffect, useState } from "react";
import { ReloadOutlined } from "@ant-design/icons";
import { Alert, Button, Flex, Select, Tag, Typography } from "antd";
import type { ColumnsType } from "antd/es/table";
import BaseTable from "../../../components/common/BaseTable";
import IdCell from "../../../components/common/IdCell";
import type { EvalCaseStatusSummary, EvalCaseStatusValue, EvalCaseType } from "../../../lib/types";
import { useEvalSuites } from "../_logic/useEvalSuites";
import { useEvalCaseStatuses } from "../_logic/useEvalCaseStatuses";
import { useEvalTrigger } from "../_logic/useEvalTrigger";
import EvalCaseDrawer from "./EvalCaseDrawer";
import TraceDrawer from "./TraceDrawer";

const CASE_STATUS_COLORS: Record<EvalCaseStatusValue, string> = {
  NEVER_RUN: "default",
  RUNNING: "gold",
  PASSED: "green",
  FAILED: "red",
};

const CASE_STATUS_LABELS: Record<EvalCaseStatusValue, string> = {
  NEVER_RUN: "Never run",
  RUNNING: "In progress",
  PASSED: "Passed",
  FAILED: "Failed",
};

const CASE_TYPE_COLORS: Record<EvalCaseType, string> = {
  LLM_EVAL: "purple",
  CODE_EVAL: "blue",
};

const CASE_TYPE_LABELS: Record<EvalCaseType, string> = {
  LLM_EVAL: "LLM eval",
  CODE_EVAL: "Code eval",
};

// Test-case-first Evaluate view: pick a suite, see every test case with its
// latest status, select one or many (or none = all) and run them against a
// chosen model/judge, then drill into one case's full run history via
// EvalCaseDrawer (ADR 0008's "Evaluate" tab).
export default function EvaluateTab() {
  const { suites, models, loading: suitesLoading, error: suitesError } = useEvalSuites();
  const [suiteId, setSuiteId] = useState<string | null>(null);
  const [model, setModel] = useState<string | null>(null);
  const [judgeModel, setJudgeModel] = useState<string | null>(null);
  const [selectedCaseIds, setSelectedCaseIds] = useState<string[]>([]);
  const [openCaseId, setOpenCaseId] = useState<string | null>(null);
  const [traceSessionId, setTraceSessionId] = useState<string | null>(null);

  const {
    items: cases,
    hasMore,
    loading: casesLoading,
    error: casesError,
    offset,
    pageSize,
    goToPage,
    reload,
    resetPage,
  } = useEvalCaseStatuses(suiteId);
  const { triggering, error: triggerError, trigger } = useEvalTrigger();

  // Default to the first suite once loaded, so the case list isn't blank on
  // first render — an admin shouldn't have to pick a suite just to see it.
  useEffect(() => {
    if (suiteId === null && suites.length > 0) {
      setSuiteId(suites[0].id);
    }
  }, [suiteId, suites]);

  async function handleRun() {
    if (!suiteId) return;
    const ok = await trigger({
      suite_id: suiteId,
      model: model || null,
      judge_model: judgeModel || null,
      case_ids: selectedCaseIds.length ? selectedCaseIds : null,
    });
    if (ok) {
      setSelectedCaseIds([]);
      await reload();
    }
  }

  const columns: ColumnsType<EvalCaseStatusSummary> = [
    {
      title: "Case",
      dataIndex: "case_id",
      width: 320,
      render: (value: string) => <IdCell value={value} />,
    },
    { title: "Task", dataIndex: "task", width: 100 },
    { title: "Question", dataIndex: "question", width: 400, ellipsis: true },
    {
      title: "Criteria",
      dataIndex: "criteria",
      width: 260,
      render: (criteria: string[]) => (
        <Flex wrap="wrap" gap={4}>
          {criteria.map((c) => (
            <Tag key={c} style={{ marginInlineEnd: 0 }}>
              {c}
            </Tag>
          ))}
        </Flex>
      ),
    },
    {
      title: "Type",
      dataIndex: "case_type",
      width: 110,
      render: (caseType: EvalCaseType) => (
        <Tag color={CASE_TYPE_COLORS[caseType]}>{CASE_TYPE_LABELS[caseType]}</Tag>
      ),
    },
    {
      title: "Status",
      dataIndex: "status",
      width: 130,
      render: (status: EvalCaseStatusValue) => (
        <Tag color={CASE_STATUS_COLORS[status]}>{CASE_STATUS_LABELS[status]}</Tag>
      ),
    },
    {
      title: "Last run",
      dataIndex: "last_run_started_at",
      width: 180,
      render: (value: string | null) => (value ? new Date(value).toLocaleString() : "—"),
    },
  ];

  return (
    <Flex vertical gap={16}>
      <Typography.Title level={3} style={{ margin: 0 }}>
        Evaluations
      </Typography.Title>
      {suitesError && <Alert type="error" message={suitesError} showIcon />}
      <Flex gap={12} wrap="wrap" align="center">
        <Select
          placeholder="Suite"
          style={{ minWidth: 220 }}
          loading={suitesLoading}
          value={suiteId ?? undefined}
          options={suites.map((s) => ({ value: s.id, label: s.name }))}
          onChange={(value) => {
            setSuiteId(value);
            setSelectedCaseIds([]);
            resetPage();
          }}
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
          {selectedCaseIds.length ? `Run selected (${selectedCaseIds.length})` : "Run all"}
        </Button>
        <Button icon={<ReloadOutlined />} disabled={!suiteId} loading={casesLoading} onClick={() => reload()}>
          Refresh
        </Button>
      </Flex>

      {(casesError || triggerError) && (
        <Alert type="error" message={casesError || triggerError} showIcon />
      )}

      <BaseTable<EvalCaseStatusSummary>
        rowKey="case_id"
        loading={casesLoading}
        columns={columns}
        dataSource={cases}
        paging={{
          offset,
          pageSize,
          hasMore,
          itemCount: cases.length,
          onPageChange: goToPage,
        }}
        rowSelection={{
          selectedRowKeys: selectedCaseIds,
          onChange: (keys) => setSelectedCaseIds(keys as string[]),
        }}
        onRow={(record) => ({
          onClick: () => setOpenCaseId(record.case_id),
          style: { cursor: "pointer" },
        })}
      />

      <EvalCaseDrawer
        suiteId={suiteId}
        caseId={openCaseId}
        paused={traceSessionId !== null}
        onClose={() => {
          setOpenCaseId(null);
          reload();
        }}
        onOpenTrace={(sessionId) => {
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
