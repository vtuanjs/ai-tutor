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

interface MockConfig {
  health: { status: string; circuits: Record<string, string> };
  threads: unknown[];
  threadDetails: Record<string, unknown>;
  chatStreamEvents: SseEvent[];
  hints: { hints: string[] };
  solution: { overview: string; steps: string[]; final_answer: string };
  user: { id: number; email: string; created_at: string };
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
  user: { id: 1, email: "student@example.com", created_at: "2026-01-01T00:00:00Z" },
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

  await page.route("**/tutor/**", async (route) => {
    const request = route.request();
    const { pathname } = new URL(request.url());

    if (pathname === "/tutor/chat/threads" && request.method() === "GET") {
      return route.fulfill({ json: config.threads });
    }

    const threadMatch = pathname.match(/^\/tutor\/chat\/threads\/(.+)$/);
    if (threadMatch && request.method() === "GET") {
      const messages = config.threadDetails[decodeURIComponent(threadMatch[1])];
      if (!messages) return route.fulfill({ status: 404, json: { detail: "Thread not found" } });
      return route.fulfill({ json: { thread_id: threadMatch[1], messages } });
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
