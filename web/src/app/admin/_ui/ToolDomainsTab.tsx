import { useState } from "react";
import { Alert, Flex, Typography } from "antd";
import type { ColumnsType } from "antd/es/table";
import BaseTable from "../../../components/common/BaseTable";
import type { ToolDomainSummary } from "../../../lib/types";
import { useToolDomains } from "../_logic/useToolDomains";
import ToolDomainDetailDrawer from "./ToolDomainDetailDrawer";

// Read-only browser for the synced tool-domain catalog (`just sync-tools`) —
// the Layer-1 taxonomy the 2-layer tool router classifies into (ADR 0002).
// tools.TOOL_DOMAIN_DESCRIPTIONS stays the runtime source of truth.
export default function ToolDomainsTab() {
  const { domains, loading, error } = useToolDomains();
  const [openId, setOpenId] = useState<string | null>(null);

  const columns: ColumnsType<ToolDomainSummary> = [
    { title: "Domain", dataIndex: "id", width: 160 },
    { title: "Description", dataIndex: "description", ellipsis: true },
    {
      title: "Last updated",
      dataIndex: "updated_at",
      width: 180,
      render: (value: string) => new Date(value).toLocaleString(),
    },
  ];

  return (
    <Flex vertical gap={16}>
      <Typography.Title level={3} style={{ margin: 0 }}>
        Tool domains
      </Typography.Title>
      {error && <Alert type="error" message={error} showIcon />}

      <BaseTable<ToolDomainSummary>
        rowKey="id"
        loading={loading}
        columns={columns}
        dataSource={domains}
        onRow={(record) => ({
          onClick: () => setOpenId(record.id),
          style: { cursor: "pointer" },
        })}
      />

      <ToolDomainDetailDrawer domainId={openId} onClose={() => setOpenId(null)} />
    </Flex>
  );
}
