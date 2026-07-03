import { useEffect, useState } from "react";
import { Badge, Flex, Typography } from "antd";
import { getJSON } from "../api.js";

const HEALTH_POLL_MS = 10_000;

export default function Header() {
  const [circuits, setCircuits] = useState(null);
  const [unreachable, setUnreachable] = useState(false);

  useEffect(() => {
    let cancelled = false;
    async function poll() {
      try {
        const body = await getJSON("/health");
        if (!cancelled) {
          setCircuits(body.circuits);
          setUnreachable(false);
        }
      } catch {
        if (!cancelled) setUnreachable(true);
      }
    }
    poll();
    const id = setInterval(poll, HEALTH_POLL_MS);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, []);

  const entries = Object.entries(circuits || {});
  const open = entries.filter(([, state]) => state !== "closed");
  const status = unreachable ? "error" : open.length ? "warning" : "success";
  const text = unreachable
    ? "backend unreachable"
    : entries.length
      ? entries.map(([provider, state]) => `${provider}: ${state}`).join(" · ")
      : "gateway ready";

  return (
    <Flex align="center" justify="space-between" className="app-header">
      <Typography.Title level={4} style={{ margin: 0 }}>
        AI Tutor
      </Typography.Title>
      <Badge status={status} text={<span className="muted">{text}</span>} />
    </Flex>
  );
}
