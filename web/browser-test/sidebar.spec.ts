import { test, expect } from "@playwright/test";
import { installApiMocks } from "./fixtures/mocks";

test("lists threads and restores a selected thread", async ({ page }) => {
  await installApiMocks(page, {
    threads: [
      { thread_id: "abc", title: "Solve x^2 = 4", created_at: "2026-01-02T00:00:00Z", pinned: false },
      { thread_id: "def", title: "Explain derivatives", created_at: "2026-01-01T00:00:00Z", pinned: false },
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
    threads: [
      {
        thread_id: "abc",
        title: "Solve x^2 = 4",
        created_at: "2026-01-01T00:00:00Z",
        pinned: false,
      },
    ],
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

test("pinning an older thread moves it above a newer one", async ({ page }) => {
  await installApiMocks(page, {
    threads: [
      { thread_id: "newer", title: "Newer thread", created_at: "2026-01-02T00:00:00Z", pinned: false },
      { thread_id: "older", title: "Older thread", created_at: "2026-01-01T00:00:00Z", pinned: false },
    ],
    threadDetails: {
      newer: [{ role: "user", content: "Newer thread" }],
      older: [{ role: "user", content: "Older thread" }],
    },
  });
  await page.goto("/");

  const items = page.locator(".chat-thread-item");
  await expect(items).toHaveCount(2);
  await expect(items.nth(0)).toContainText("Newer thread");
  await expect(items.nth(1)).toContainText("Older thread");

  await items.nth(1).getByRole("button", { name: "Pin conversation" }).click();

  await expect(items.nth(0)).toContainText("Older thread");
  await expect(items.nth(1)).toContainText("Newer thread");
  await expect(items.nth(0).getByRole("button", { name: "Unpin conversation" })).toBeVisible();

  await items.nth(0).getByRole("button", { name: "Unpin conversation" }).click();

  await expect(items.nth(0)).toContainText("Newer thread");
  await expect(items.nth(1)).toContainText("Older thread");
});
