import { test, expect } from "@playwright/test";

// Run with PILOT_API_URL pointing at the isolated, imported FastAPI instance.
// No routes or WebSockets are intercepted in this suite.
test("annual Parquet observations reach the dashboard via FastAPI", async ({ page }) => {
  const api = process.env.PILOT_API_URL!;
  const history = page.waitForResponse(response =>
    response.url().startsWith(api + "/api/v1/prices/Wheat/Nagod%20APMC?") &&
    response.url().includes("end_date=2026-04-20") && response.status() === 200);
  await page.goto("/dashboard");
  const payload = await (await history).json();
  expect(payload.total_records).toBe(60);
  expect(payload.prices.at(-1)).toMatchObject({
    mandi: "Nagod APMC", date: "2026-04-20", min_price: 2150, modal_price: 2295, max_price: 2295,
  });
  expect(payload).toMatchObject({ source: "agmarknet-parquet", freshness: "stale", district: "Satna" });
  await expect(page.getByText(/Last observation 2026-04-20/)).toContainText("agmarknet-parquet");
  await expect(page.getByText(/Latest reported price on/)).toContainText("₹2,295");
  await expect(page.getByText(/Stale market data/)).toBeVisible();
  await expect(page.locator(".recharts-wrapper").first()).toBeVisible();
  await expect(page.getByText(/Forecast model unavailable/)).toBeVisible({ timeout: 15000 });
  await expect(page.getByText(/^(SELL|HOLD)$/)).toHaveCount(0);

  const crop = page.getByRole("combobox", { name: "Commodity" });
  const mandi = page.getByRole("combobox", { name: "Mandi and variety" });
  await crop.selectOption({ label: "Potato" });
  await expect(mandi.locator("option")).toHaveCount(1);
  await expect(mandi).toContainText("Kanchanpur");
  await expect(page.getByText(/Latest reported price on/)).toContainText("₹1,200");
  await crop.selectOption({ label: "Rice" });
  await expect(mandi.locator("option")).toHaveCount(2);
  const id = await mandi.locator("option", { hasText: "Kanchanpur" }).getAttribute("value");
  await mandi.selectOption(id!);
  await expect(page.getByText(/Latest reported price on/)).toContainText("₹3,200");
  await expect(page.getByText(/Last observation 2026-04-19/)).toBeVisible();
});
