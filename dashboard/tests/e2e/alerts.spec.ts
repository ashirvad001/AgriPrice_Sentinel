import { test, expect, type Page, type Route } from "@playwright/test";

const subscribe = "**/api/v1/alerts/subscribe";
const button = (page: Page) => page.getByRole("button", { name: /Subscribe to Alerts/ });
const crop = (page: Page, name: string) => page.getByRole("button", { name: new RegExp(name) });
const confirm = (route: Route) => route.fulfill({ status: 201, json: {
  ...route.request().postDataJSON(), id: 1, is_active: true, created_at: new Date().toISOString(),
} });

test.beforeEach(async ({ page }) => {
  await page.route("**/api/v1/**", route => route.abort());
  await page.route("**/api/v1/markets**", route => route.fulfill({ json: ["Wheat", "Rice"].map((crop, i) => ({
    crop, series_id: String(i).repeat(64), mandi: "Lucknow Mandi", state: "Uttar Pradesh", district: "Lucknow",
    variety: "", grade: "", source: "agmarknet-parquet", unit: "INR/quintal", last_observation_date: "2026-04-20",
    freshness: "stale",
  })) }));
  await page.addInitScript(() => {
    localStorage.setItem("auth_token", "fixture");
    localStorage.setItem("auth_user", JSON.stringify({ phone: "0000000000", full_name: null }));
  });
  await page.goto("/alerts");
  await expect(button(page)).toBeEnabled();
  await crop(page, "Wheat").click();
  await page.getByLabel(/Alert Threshold/).fill("3030");
});

for (const [status, message] of [
  [401, "Please sign in again"],
  [422, "Invalid threshold"],
  [500, "Subscription request failed"],
  [201, "unexpected data"],
] as const) {
  test(`unconfirmed subscription (${status}) preserves input and restores controls`, async ({ page }) => {
    await page.route(subscribe, route => route.fulfill({ status, json: { detail: [{ msg: "Invalid threshold" }] } }));
    await button(page).click();
    await expect(page.locator("form").getByRole("alert")).toContainText(message);
    await expect(page.getByLabel(/Alert Threshold/)).toHaveValue("3030");
    await expect(crop(page, "Wheat")).toHaveAttribute("aria-pressed", "true");
    await expect(button(page)).toBeEnabled();
    await expect(page.getByText("Subscription saved")).toHaveCount(0);
  });
}

test("only confirms a matching saved subscription and prevents overlapping submits", async ({ page }) => {
  let count = 0;
  let release!: () => void;
  const gate = new Promise<void>(resolve => { release = resolve; });
  await page.route(subscribe, async route => {
    count++;
    expect(route.request().headers().authorization).toBe("Bearer fixture");
    expect(route.request().postDataJSON()).toEqual({ crop: "Wheat", mandi: "Lucknow Mandi", threshold_price: 3030 });
    await gate;
    await confirm(route);
  });
  await button(page).click();
  await expect(page.getByRole("button", { name: /Subscribing/ })).toBeDisabled();
  await expect(page.getByText("Subscription saved")).toHaveCount(0);
  await page.evaluate(() => document.querySelector("form")!.requestSubmit());
  await expect(page.getByRole("button", { name: /Subscribing/ })).toBeDisabled();
  release();
  await expect(page.getByText("Subscription saved")).toBeVisible();
  expect(count).toBe(1);
});

test("partial success retries only the unconfirmed crops", async ({ page }) => {
  const sent: string[] = [];
  await crop(page, "Rice").click();
  await page.route(subscribe, route => {
    sent.push(route.request().postDataJSON().crop);
    return sent.length === 2 ? route.abort() : confirm(route);
  });
  await button(page).click();
  await expect(page.locator("form").getByRole("alert")).toContainText("Saved Wheat. Rice was not confirmed.");
  await button(page).click();
  await expect(page.getByText("Subscription saved")).toBeVisible();
  expect(sent).toEqual(["Wheat", "Rice", "Rice"]);
});

test("a mismatched confirmation cannot count as the selected subscription", async ({ page }) => {
  await page.route(subscribe, route => route.fulfill({ status: 201, json: {
    ...route.request().postDataJSON(), crop: "Rice", id: 5, is_active: true, created_at: new Date().toISOString(),
  } }));
  await button(page).click();
  await expect(page.locator("form").getByRole("alert")).toContainText("unexpected data");
  await expect(button(page)).toBeEnabled();
  await expect(page.getByText("Subscription saved")).toHaveCount(0);
});

test("invalid prices stay editable and never reach the API", async ({ page }) => {
  let sent = false;
  await page.route(subscribe, route => {
    sent = true;
    return confirm(route);
  });
  await page.getByLabel(/Alert Threshold/).fill("-1");
  await button(page).click();
  await expect(page.getByText("Price must be positive")).toBeVisible();
  await expect(page.getByLabel(/Alert Threshold/)).toHaveValue("-1");
  await expect(button(page)).toBeEnabled();
  expect(sent).toBe(false);
});
