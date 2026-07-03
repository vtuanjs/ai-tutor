import { useState } from "react";
import { Alert, Button, Flex, Form, Input, Typography } from "antd";
import { postJSON } from "../api.js";
import Markdown from "../Markdown.jsx";

function Card({ label, content, variant }) {
  return (
    <div className={`card${variant ? ` ${variant}` : ""}`}>
      <Typography.Text className="card-label">{label}</Typography.Text>
      <Markdown text={content} />
    </div>
  );
}

export default function SolutionPanel() {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [solution, setSolution] = useState(null);

  async function onFinish(values) {
    setLoading(true);
    setError(null);
    setSolution(null);
    try {
      setSolution(await postJSON("/tutor/solution", { question: values.question }));
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  }

  return (
    <Flex vertical gap={16} className="panel-body">
      <Form layout="vertical" name="solution" onFinish={onFinish}>
        <Form.Item
          name="question"
          label="Question"
          rules={[{ required: true, message: "Enter a question" }]}
        >
          <Input.TextArea rows={3} placeholder="e.g. Solve x² − 5x + 6 = 0" />
        </Form.Item>
        <Form.Item>
          <Button type="primary" htmlType="submit" loading={loading}>
            Get worked solution
          </Button>
        </Form.Item>
      </Form>

      {error && <Alert type="error" message={error} showIcon />}

      {solution && (
        <Flex vertical gap={12}>
          <Card label="Approach" content={solution.overview} />
          {solution.steps.map((step, i) => (
            <Card key={i} label={`Step ${i + 1}`} content={step} />
          ))}
          <Card label="Final answer" content={solution.final_answer} variant="answer" />
        </Flex>
      )}
    </Flex>
  );
}
