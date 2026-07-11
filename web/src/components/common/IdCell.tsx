import { Typography } from "antd";

// Full, monospace id with a copy icon — ids (ULIDs/UUIDs/slugs) must stay
// fully legible and copyable without truncation, since a truncated id can't
// be pasted into a query or compared against a log line.
export default function IdCell({ value }: { value: string }) {
  return (
    <Typography.Text code copyable={{ text: value }} style={{ whiteSpace: "nowrap" }}>
      {value}
    </Typography.Text>
  );
}
