import { Alert, Descriptions, Drawer, Flex, Spin, Typography } from "antd";
import { usePromptDetail } from "../_logic/usePrompts";

// Read-only detail view for one synced prompt — opened from a row click in
// PromptsTab (list-drives-drawer pattern, mirroring EvalCaseDrawer). Prompt
// text is never editable here: data/prompts/*.yaml is the runtime source of
// truth (ADR 0009), this is a browsable mirror.
export default function PromptDetailDrawer({
  name,
  onClose,
}: {
  name: string | null;
  onClose: () => void;
}) {
  const { detail, loading, error } = usePromptDetail(name);

  return (
    <Drawer open={name !== null} onClose={onClose} width={720} title={name ? `Prompt — ${name}` : "Prompt"}>
      {loading && (
        <Flex align="center" justify="center" style={{ minHeight: 200 }}>
          <Spin size="large" />
        </Flex>
      )}
      {error && <Alert type="error" message={error} showIcon />}
      {detail && !loading && (
        <Flex vertical gap={16}>
          <Descriptions column={1} size="small" bordered>
            <Descriptions.Item label="Description">{detail.description}</Descriptions.Item>
            <Descriptions.Item label="Content hash">
              <Typography.Text copyable style={{ fontFamily: "monospace", fontSize: 12 }}>
                {detail.content_hash}
              </Typography.Text>
            </Descriptions.Item>
            <Descriptions.Item label="Last synced">
              {new Date(detail.synced_at).toLocaleString()}
            </Descriptions.Item>
          </Descriptions>
          <Typography.Paragraph
            copyable={{ text: detail.prompt }}
            style={{
              whiteSpace: "pre-wrap",
              fontFamily: "monospace",
              fontSize: 13,
              background: "rgba(127, 127, 127, 0.08)",
              padding: 12,
              borderRadius: 6,
            }}
          >
            {detail.prompt}
          </Typography.Paragraph>
        </Flex>
      )}
    </Drawer>
  );
}
