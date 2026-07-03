// Shared route mocks for the browser tests: every backend endpoint the app
// calls is stubbed here, so specs run against a UI wired to fake data rather
// than a live FastAPI/LLM backend. Import `installApiMocks` and override
// only the pieces a given test cares about.

export function sseBody(events) {
  return events.map(({ event, data }) => `event: ${event}\ndata: ${data}`).join("\n\n") + "\n\n";
}

const DEFAULTS = {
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
};

export async function installApiMocks(page, overrides = {}) {
  const config = { ...DEFAULTS, ...overrides };

  await page.route("**/health", (route) => route.fulfill({ json: config.health }));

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
