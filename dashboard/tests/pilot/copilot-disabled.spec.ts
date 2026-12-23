import { expect, test } from "@playwright/test";

test("disabled Copilot has no send path and keeps market navigation", async ({page}) => {
  await page.goto("/dashboard/assistant");
  await expect(page.getByText("AI disabled")).toBeVisible();
  await page.getByRole("button",{name:"Show available historical wheat markets."}).click();
  await expect(page.getByLabel("Send")).toBeDisabled();
  await expect(page.getByRole("link",{name:"Decision Assistant"})).toBeVisible();
  if (process.env.COPILOT_SCREENSHOTS) await page.screenshot({path:process.env.COPILOT_SCREENSHOTS+"-disabled.png"});
});
