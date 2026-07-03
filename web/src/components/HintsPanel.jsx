import { useState } from "react";
import { Alert, Button, Flex, Form, Input, List, Typography } from "antd";
import { postJSON } from "../api.js";
import Markdown from "../Markdown.jsx";

export default function HintsPanel() {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [hints, setHints] = useState(null);

  async function onFinish(values) {
    setLoading(true);
    setError(null);
    setHints(null);
    try {
      const data = await postJSON("/tutor/hints", {
        question: values.question,
        student_attempt: values.student_attempt || null,
      });
      setHints(data.hints);
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  }

  return (
    <Flex vertical gap={16} className="panel-body">
      <Form layout="vertical" name="hints" onFinish={onFinish}>
        <Form.Item
          name="question"
          label="Question"
          rules={[{ required: true, message: "Enter a question" }]}
        >
          <Input.TextArea rows={3} placeholder="e.g. Solve x² − 5x + 6 = 0" />
        </Form.Item>
        <Form.Item name="student_attempt" label="Your attempt so far (optional)">
          <Input.TextArea rows={2} placeholder="What have you tried?" />
        </Form.Item>
        <Form.Item>
          <Button type="primary" htmlType="submit" loading={loading}>
            Get hints
          </Button>
        </Form.Item>
      </Form>

      {error && <Alert type="error" message={error} showIcon />}

      {hints && (
        <List
          className="cards"
          dataSource={hints}
          renderItem={(hint, i) => (
            <List.Item className="card">
              <Flex vertical style={{ width: "100%" }}>
                <Typography.Text className="card-label">Hint {i + 1}</Typography.Text>
                <Markdown text={hint} />
              </Flex>
            </List.Item>
          )}
        />
      )}
    </Flex>
  );
}
