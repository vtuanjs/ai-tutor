// Shared route mocks for the browser tests: every backend endpoint the app
// calls is stubbed here, so specs run against a UI wired to fake data rather
// than a live FastAPI/LLM backend. Import `installApiMocks` and override
// only the pieces a given test cares about.
import type { Page } from "@playwright/test";

interface SseEvent {
  event: string;
  data: string;
}

export function sseBody(events: SseEvent[]): string {
  return events.map(({ event, data }) => `event: ${event}\ndata: ${data}`).join("\n\n") + "\n\n";
}

interface MockThread {
  thread_id: string;
  title: string;
  created_at: string;
  pinned: boolean;
}

interface MockConfig {
  health: { status: string; circuits: Record<string, string> };
  threads: MockThread[];
  threadDetails: Record<string, unknown>;
  chatStreamEvents: SseEvent[];
  hints: { hints: string[] };
  solution: { overview: string; steps: string[]; final_answer: string };
  user: { id: number; email: string; type: "USER" | "ADMIN"; created_at: string };
}

const DEFAULTS: MockConfig = {
  health: { status: "ok", circuits: {} },
  threads: [],
  threadDetails: {},
  chatStreamEvents: [
    { event: "thread", data: "mock-thread" },
    { event: "token", data: "Mocked reply." },
    { event: "done", data: "" },
  ],
  hints: { hints: ["Mock hint."] },
  solution: { overview: "Mock overview.", steps: ["Mock step."], final_answer: "Mock answer." },
  user: {
    id: 1,
    email: "student@example.com",
    type: "USER",
    created_at: "2026-01-01T00:00:00Z",
  },
};

const MOCK_ACCESS_TOKEN = "mock-access-token";

// The app calls /auth/refresh + /auth/me on boot to establish a session —
// mocking those two here is what makes every spec below land on the
// authenticated tutor page without driving the login form. auth.spec.ts
// covers the login form itself with its own routes.
export async function installAuthMocks(page: Page, config: MockConfig = DEFAULTS) {
  await page.route("**/auth/refresh", (route) =>
    route.fulfill({ json: { access_token: MOCK_ACCESS_TOKEN, token_type: "bearer" } })
  );
  await page.route("**/auth/me", (route) => route.fulfill({ json: config.user }));
  await page.route("**/auth/logout", (route) => route.fulfill({ status: 204, body: "" }));
}

export async function installApiMocks(page: Page, overrides: Partial<MockConfig> = {}) {
  const config: MockConfig = { ...DEFAULTS, ...overrides };

  await page.route("**/health", (route) => route.fulfill({ json: config.health }));
  await installAuthMocks(page, config);

  // Mutable so a spec can pin/unpin/rename/delete and see GET
  // /tutor/chat/threads reflect it — mirrors the backend's pinned-first
  // ordering (see ChatThreadStore.list_owners_for_user) closely enough for
  // a UI test.
  const pinnedIds = new Set(config.threads.filter((t) => t.pinned).map((t) => t.thread_id));
  const titleOverrides = new Map<string, string>();
  const deletedIds = new Set<string>();

  await page.route("**/tutor/**", async (route) => {
    const request = route.request();
    const { pathname } = new URL(request.url());

    if (pathname === "/tutor/chat/threads" && request.method() === "GET") {
      const threads = config.threads
        .filter((t) => !deletedIds.has(t.thread_id))
        .map((t) => ({
          ...t,
          pinned: pinnedIds.has(t.thread_id),
          title: titleOverrides.get(t.thread_id) ?? t.title,
        }))
        .sort((a, b) => Number(b.pinned) - Number(a.pinned));
      return route.fulfill({ json: { threads, has_more: false } });
    }

    const pinMatch = pathname.match(/^\/tutor\/chat\/threads\/([^/]+)\/pin$/);
    if (pinMatch && (request.method() === "POST" || request.method() === "DELETE")) {
      if (request.method() === "POST") pinnedIds.add(pinMatch[1]);
      else pinnedIds.delete(pinMatch[1]);
      return route.fulfill({ status: 204, body: "" });
    }

    const threadMatch = pathname.match(/^\/tutor\/chat\/threads\/([^/]+)$/);
    if (threadMatch && request.method() === "GET") {
      const messages = config.threadDetails[decodeURIComponent(threadMatch[1])];
      if (!messages) return route.fulfill({ status: 404, json: { detail: "Thread not found" } });
      return route.fulfill({
        json: { thread_id: threadMatch[1], messages, has_more: false, next_before: null },
      });
    }

    if (threadMatch && request.method() === "PATCH") {
      const { title } = request.postDataJSON() as { title: string };
      titleOverrides.set(decodeURIComponent(threadMatch[1]), title);
      return route.fulfill({ status: 204, body: "" });
    }

    if (threadMatch && request.method() === "DELETE") {
      deletedIds.add(decodeURIComponent(threadMatch[1]));
      return route.fulfill({ status: 204, body: "" });
    }

    if (pathname === "/tutor/chat/stream" && request.method() === "POST") {
      return route.fulfill({
        contentType: "text/event-stream",
        body: sseBody(config.chatStreamEvents),
      });
    }

    if (pathname === "/tutor/hints" && request.method() === "POST") {
      return route.fulfill({ json: config.hints });
    }

    if (pathname === "/tutor/solution" && request.method() === "POST") {
      return route.fulfill({ json: config.solution });
    }

    return route.continue();
  });
}

export interface MockEscalation {
  id: string;
  tool_domain: string;
  source: string;
  name: string | null;
  status: string;
  question: string;
  created_at: string;
  promoted_at: string | null;
  model_chain: string[];
  thinking_budget_tokens: number;
  reply_schema: string;
  reply_payload: Record<string, unknown>;
  thread_id: string | null;
  user_id: number | null;
  request_id: string | null;
}

export function mockEscalation(overrides: Partial<MockEscalation> = {}): MockEscalation {
  return {
    id: "esc-1",
    tool_domain: "escalation",
    source: "ai_tutor",
    name: null,
    status: "NEW",
    question: "integrate x^2 * sin(x) dx",
    created_at: "2026-07-06T12:00:00Z",
    promoted_at: null,
    model_chain: ["ollama:qwen3:4b"],
    thinking_budget_tokens: 1024,
    reply_schema: "EscalationOutput",
    reply_payload: { steps: ["integrate by parts"], final_answer: "the answer" },
    thread_id: null,
    user_id: null,
    request_id: null,
    ...overrides,
  };
}

// Stubs the /admin escalation API for the admin spec. `escalations` is a
// mutable list so a PATCH updates it and the follow-up GET reflects the change.
export async function installAdminMocks(page: Page, escalations: MockEscalation[]) {
  const rows = [...escalations];

  await page.route("**/admin/escalations**", async (route) => {
    const request = route.request();
    const { pathname } = new URL(request.url());

    const detailMatch = pathname.match(/^\/admin\/escalations\/([^/]+)$/);
    if (detailMatch) {
      const id = decodeURIComponent(detailMatch[1]);
      const idx = rows.findIndex((r) => r.id === id);
      if (idx === -1) return route.fulfill({ status: 404, json: { detail: "not found" } });
      if (request.method() === "PATCH") {
        const patch = request.postDataJSON() as { name?: string | null; status?: string | null };
        if (patch.name !== undefined && patch.name !== null) rows[idx].name = patch.name;
        if (patch.status) rows[idx].status = patch.status;
      }
      return route.fulfill({ json: rows[idx] });
    }

    // The glob also catches Vite's own source modules under
    // /src/app/admin/escalations/* — pass those through to the dev server
    // instead of answering them with JSON (same route.continue() escape
    // hatch installApiMocks uses for /src/app/tutor/*).
    if (!pathname.startsWith("/admin/escalations")) return route.continue();

    // List: strip the detail-only fields down to the summary shape.
    const items = rows.map((r) => ({
      id: r.id,
      tool_domain: r.tool_domain,
      source: r.source,
      name: r.name,
      status: r.status,
      question: r.question,
      created_at: r.created_at,
      promoted_at: r.promoted_at,
    }));
    return route.fulfill({ json: { items, has_more: false } });
  });
}
