import { Flex, Table, Typography } from "antd";
import type { ColumnsType } from "antd/es/table";

// Placeholder page — table is mock data until the dataset feature is implemented.
interface MockDataset {
  id: string;
  name: string;
  domain: string;
  itemCount: number;
  updatedAt: string;
}

const MOCK_DATASETS: MockDataset[] = [
  { id: "1", name: "math-grade5-basics", domain: "math", itemCount: 42, updatedAt: "2026-06-02T10:00:00Z" },
  { id: "2", name: "physics-mechanics", domain: "physics", itemCount: 18, updatedAt: "2026-06-10T14:30:00Z" },
  { id: "3", name: "chat-followups", domain: "chat", itemCount: 65, updatedAt: "2026-07-01T09:15:00Z" },
];

const columns: ColumnsType<MockDataset> = [
  { title: "Name", dataIndex: "name" },
  { title: "Domain", dataIndex: "domain", width: 160 },
  { title: "Items", dataIndex: "itemCount", width: 100 },
  {
    title: "Updated",
    dataIndex: "updatedAt",
    width: 200,
    render: (value: string) => new Date(value).toLocaleString(),
  },
];

export default function DatasetsTab() {
  return (
    <Flex vertical gap={16}>
      <Typography.Title level={3} style={{ margin: 0 }}>
        Dataset
      </Typography.Title>
      <Typography.Text type="secondary">Mock data — dataset management is not implemented yet.</Typography.Text>
      <Table<MockDataset> rowKey="id" columns={columns} dataSource={MOCK_DATASETS} pagination={false} />
    </Flex>
  );
}
