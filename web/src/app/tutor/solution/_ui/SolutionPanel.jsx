import { Alert, Button, Flex, Form, Input, Typography } from "antd";
import Markdown from "../../../../components/common/Markdown.jsx";
import ImageAttachmentField from "../../../../components/common/ImageAttachmentField.jsx";
import { useImageAttachment } from "../../../../hooks/useImageAttachment.js";
import { useSolution } from "../_logic/useSolution.js";

function Card({ label, content, variant }) {
  return (
    <div className={`card${variant ? ` ${variant}` : ""}`}>
      <Typography.Text className="card-label">{label}</Typography.Text>
      <Markdown text={content} />
    </div>
  );
}

export default function SolutionPanel() {
  const { submit, loading, error, solution } = useSolution();
  const image = useImageAttachment();

  function handleFinish(values) {
    submit({ ...values, image_path: image.path });
    image.clear();
  }

  return (
    <Flex vertical gap={16} className="panel-body">
      <Form layout="vertical" name="solution" onFinish={handleFinish}>
        <Form.Item
          name="question"
          label="Question"
          rules={[{ required: true, message: "Enter a question" }]}
        >
          <Input.TextArea rows={3} placeholder="e.g. Solve x² − 5x + 6 = 0" />
        </Form.Item>
        <ImageAttachmentField image={image} />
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
