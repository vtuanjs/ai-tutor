import { test, expect } from "@playwright/test";
import { installApiMocks, installAdminMocks, mockEscalation } from "./fixtures/mocks";

const ADMIN_USER = {
  id: 1,
  email: "admin@example.com",
  type: "ADMIN" as const,
  created_at: "2026-01-01T00:00:00Z",
};

test("admin sees the Admin nav, lists escalations, and edits one", async ({ page }) => {
  await installApiMocks(page, { user: ADMIN_USER });
  await installAdminMocks(page, [
    mockEscalation({ id: "esc-1", question: "integrate x^2 * sin(x) dx", status: "NEW" }),
  ]);
  await page.goto("/");

  await page.getByRole("button", { name: "Admin" }).click();
  await expect(page).toHaveURL(/\/admin$/);
  await expect(page.getByText("integrate x^2 * sin(x) dx")).toBeVisible();

  await page.getByText("integrate x^2 * sin(x) dx").click();
  await expect(page).toHaveURL(/\/admin\/escalations\/esc-1$/);
  await expect(page.getByText("integrate by parts")).toBeVisible();

  await page.getByLabel("Name (unique label)").fill("integration-by-parts");
  // AntD Select's clickable area is the selector container, not its 0-size
  // search input; the detail form has exactly one Select.
  await page.locator(".ant-select-selector").click();
  await page.getByTitle("In progress").click();
  await page.getByRole("button", { name: "Save" }).click();

  // The mock persists the PATCH; go back to the list and confirm the new status.
  await page.getByRole("button", { name: "Back to list" }).click();
  await expect(page.getByText("IN_PROGRESS")).toBeVisible();
});

test("a non-admin user cannot reach /admin", async ({ page }) => {
  await installApiMocks(page); // default user.type === "USER"
  await page.goto("/admin");

  // RequireAdmin redirects back to the tutor; the Admin nav is never rendered.
  await expect(page.getByRole("menuitem", { name: "Chat" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Admin" })).toHaveCount(0);
});
