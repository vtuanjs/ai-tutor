import { test, expect } from "@playwright/test";
import { installApiMocks } from "./fixtures/mocks.js";

test("sends a message and renders the streamed markdown/math reply", async ({ page }) => {
  await installApiMocks(page, {
    chatStreamEvents: [
      { event: "thread", data: "t1" },
      { event: "token", data: "The answer is " },
      { event: "token", data: "$x^2$" },
      { event: "done", data: "" },
    ],
  });
  await page.goto("/");
  await expect(page.getByText("AI Tutor")).toBeVisible();

  await page.getByPlaceholder("Ask the tutor anything…").fill("What is x squared?");
  await page.getByRole("button", { name: "Send" }).click();

  await expect(page.locator(".msg.user")).toHaveText("What is x squared?");
  // KaTeX renders $x^2$ into a `.katex` element, proving Markdown.jsx ran.
  await expect(page.locator(".msg.assistant .katex")).toBeVisible();
});

test("shows an error bubble when the backend reports an error", async ({ page }) => {
  await installApiMocks(page, {
    chatStreamEvents: [
      { event: "thread", data: "t1" },
      { event: "error", data: "All providers failed" },
    ],
  });
  await page.goto("/");

  await page.getByPlaceholder("Ask the tutor anything…").fill("hi");
  await page.getByRole("button", { name: "Send" }).click();

  await expect(page.locator(".msg.error")).toHaveText("All providers failed");
  // The empty assistant placeholder bubble should be cleaned up, not left dangling.
  await expect(page.locator(".msg.assistant")).toHaveCount(0);
});

test("Enter sends, Shift+Enter inserts a newline", async ({ page }) => {
  await installApiMocks(page);
  await page.goto("/");

  const input = page.getByPlaceholder("Ask the tutor anything…");
  await input.fill("line one");
  await input.press("Shift+Enter");
  await input.type("line two");
  await expect(input).toHaveValue("line one\nline two");

  await input.press("Enter");
  await expect(page.locator(".msg.user")).toHaveText("line one\nline two");
  await expect(input).toHaveValue("");
});
