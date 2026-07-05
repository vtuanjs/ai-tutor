import { test, expect } from "@playwright/test";
import { installApiMocks } from "./fixtures/mocks.js";

test("lists threads and restores a selected thread", async ({ page }) => {
  await installApiMocks(page, {
    threads: [
      { thread_id: "abc", title: "Solve x^2 = 4", updated_at: "2026-01-02T00:00:00Z" },
      { thread_id: "def", title: "Explain derivatives", updated_at: "2026-01-01T00:00:00Z" },
    ],
    threadDetails: {
      abc: [
        { role: "user", content: "Solve x^2 = 4" },
        { role: "assistant", content: "$x = \\pm 2$" },
      ],
    },
  });
  await page.goto("/");

  await expect(page.getByText("Solve x^2 = 4")).toBeVisible();
  await expect(page.getByText("Explain derivatives")).toBeVisible();

  await page.getByText("Solve x^2 = 4").click();
  await expect(page.locator(".msg.user")).toHaveText("Solve x^2 = 4");
  await expect(page.locator(".msg.assistant .katex")).toBeVisible();
});

test("new chat clears the active conversation", async ({ page }) => {
  await installApiMocks(page, {
    threads: [{ thread_id: "abc", title: "Solve x^2 = 4", updated_at: "2026-01-01T00:00:00Z" }],
    threadDetails: { abc: [{ role: "user", content: "hi" }] },
  });
  await page.goto("/");

  await page.getByText("Solve x^2 = 4").click();
  await expect(page.locator(".msg")).toHaveCount(1);

  await page.getByRole("button", { name: "New chat" }).click();
  await expect(page.locator(".msg")).toHaveCount(0);
});

test("shows an empty state with no threads", async ({ page }) => {
  await installApiMocks(page, { threads: [] });
  await page.goto("/");
  await expect(page.getByText("No conversations yet")).toBeVisible();
});
