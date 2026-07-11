import { useState } from "react";
import { ReloadOutlined } from "@ant-design/icons";
import { Alert, Button, Flex, Input, Popconfirm, Typography } from "antd";
import type { ColumnsType } from "antd/es/table";
import BaseTable from "../../../components/common/BaseTable";
import type { SemanticCacheEntrySummary } from "../../../lib/types";
import { useSemanticCache } from "../_logic/useSemanticCache";
import SemanticCacheEntryDrawer from "./SemanticCacheEntryDrawer";

export default function SemanticCacheTab() {
  const {
    items,
    hasMore,
    loading,
    error,
    offset,
    pageSize,
    namespace,
    setNamespace,
    goToPage,
    deleteEntry,
    clearAll,
    reload,
  } = useSemanticCache();
  const [openId, setOpenId] = useState<string | null>(null);

  const columns: ColumnsType<SemanticCacheEntrySummary> = [
    { title: "Namespace", dataIndex: "namespace", width: 200, ellipsis: true },
    {
      title: "Source ref",
      dataIndex: "source_ref",
      width: 200,
      render: (value: string | null) =>
        value || <Typography.Text type="secondary">—</Typography.Text>,
    },
    { title: "Payload preview", dataIndex: "payload_preview", ellipsis: true },
    {
      title: "Created",
      dataIndex: "created_at",
      width: 180,
      render: (value: string) => new Date(value).toLocaleString(),
    },
    {
      title: "Action",
      key: "action",
      width: 100,
      render: (_, record) => (
        <Popconfirm
          title="Revoke this cached entry?"
          onConfirm={() => deleteEntry(record.id)}
        >
          <Button size="small" danger onClick={(e) => e.stopPropagation()}>
            Revoke
          </Button>
        </Popconfirm>
      ),
    },
  ];

  return (
    <Flex vertical gap={16}>
      <Flex align="center" justify="space-between">
        <Typography.Title level={3} style={{ margin: 0 }}>
          Semantic Cache
        </Typography.Title>
        <Flex gap={8}>
          <Button icon={<ReloadOutlined />} onClick={reload} loading={loading}>
            Refresh
          </Button>
          <Popconfirm
            title={namespace ? `Revoke every entry in "${namespace}"?` : "Revoke every entry?"}
            onConfirm={clearAll}
          >
            <Button danger>Revoke All</Button>
          </Popconfirm>
        </Flex>
      </Flex>
      <Typography.Text type="secondary">
        Embedding-similarity reply cache used by escalation — a hit serves a previously generated
        answer for a similar (not identical) question.
      </Typography.Text>

      <Flex gap={12} wrap="wrap">
        <Input
          allowClear
          placeholder="Filter by namespace"
          style={{ minWidth: 240 }}
          value={namespace ?? undefined}
          onChange={(e) => setNamespace(e.target.value || null)}
        />
      </Flex>

      {error && <Alert type="error" message={error} showIcon />}

      <BaseTable<SemanticCacheEntrySummary>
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
          onClick: () => setOpenId(record.id),
          style: { cursor: "pointer" },
        })}
      />

      <SemanticCacheEntryDrawer entryId={openId} onClose={() => setOpenId(null)} />
    </Flex>
  );
}
