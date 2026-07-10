import { Alert, Descriptions, Drawer, Flex, Spin, Typography } from "antd";
import { useFewShotExampleDetail } from "../_logic/useFewShotExamples";

// Read-only detail view for one banked few-shot example — opened from a row
// click in FewShotExamplesTab (list-drives-drawer pattern, mirroring
// PromptDetailDrawer). Shows whichever of hint_output/solution_output is
// populated (a question may have either, both, or neither yet).
export default function FewShotExampleDetailDrawer({
  exampleKey,
  onClose,
}: {
  exampleKey: string | null;
  onClose: () => void;
}) {
  const { detail, loading, error } = useFewShotExampleDetail(exampleKey);

  return (
    <Drawer
      open={exampleKey !== null}
      onClose={onClose}
      width={720}
      title={exampleKey ? `Example — ${exampleKey}` : "Example"}
    >
      {loading && (
        <Flex align="center" justify="center" style={{ minHeight: 200 }}>
          <Spin size="large" />
        </Flex>
      )}
      {error && <Alert type="error" message={error} showIcon />}
      {detail && !loading && (
        <Flex vertical gap={16}>
          <Descriptions column={1} size="small" bordered>
            <Descriptions.Item label="Question">{detail.question}</Descriptions.Item>
            <Descriptions.Item label="Content hash">
              <Typography.Text copyable style={{ fontFamily: "monospace", fontSize: 12 }}>
                {detail.content_hash}
              </Typography.Text>
            </Descriptions.Item>
            <Descriptions.Item label="Last updated">
              {new Date(detail.updated_at).toLocaleString()}
            </Descriptions.Item>
          </Descriptions>

          {detail.hint_output && (
            <div>
              <Typography.Title level={5}>Hint output</Typography.Title>
              <Typography.Paragraph
                copyable={{ text: JSON.stringify(detail.hint_output, null, 2) }}
                style={{
                  whiteSpace: "pre-wrap",
                  fontFamily: "monospace",
                  fontSize: 12,
                  background: "rgba(127, 127, 127, 0.08)",
                  padding: 12,
                  borderRadius: 6,
                }}
              >
                {JSON.stringify(detail.hint_output, null, 2)}
              </Typography.Paragraph>
            </div>
          )}

          {detail.solution_output && (
            <div>
              <Typography.Title level={5}>Solution output</Typography.Title>
              <Typography.Paragraph
                copyable={{ text: JSON.stringify(detail.solution_output, null, 2) }}
                style={{
                  whiteSpace: "pre-wrap",
                  fontFamily: "monospace",
                  fontSize: 12,
                  background: "rgba(127, 127, 127, 0.08)",
                  padding: 12,
                  borderRadius: 6,
                }}
              >
                {JSON.stringify(detail.solution_output, null, 2)}
              </Typography.Paragraph>
            </div>
          )}
        </Flex>
      )}
    </Drawer>
  );
}
