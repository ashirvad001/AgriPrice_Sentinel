import { test, expect } from "@playwright/test";

// Run against the verified copy made with scripts.prepare_replay. No interception.
test("verified historical observations reach the dashboard through XGBoost", async ({ page, request }) => {
  const api = process.env.PILOT_API_URL!;
  const markets = await (await request.get(api + "/api/v1/markets?crop=Wheat&mandi=Agra")).json();
  const series = markets.find((m: { variety: string }) => m.variety === "Dara");
  expect(series).toBeTruthy();
  const endpoint = api + "/api/v1/forecast/Wheat/Agra";
  let writes = 0;
  page.on("request", req => {
    if (req.url().startsWith(api) && ["POST", "PUT", "DELETE", "PATCH"].includes(req.method())) writes++;
  });
  await page.goto("/dashboard/Wheat/Agra?series_id=" + series.series_id);
  await expect(page.getByText(/Forecast model unavailable/)).toBeVisible({ timeout: 15000 });
  await page.getByRole("button", { name: "Historical Replay" }).click();
  const prepared = page.getByRole("combobox", { name: "Prepared dates" });
  await expect(prepared).toContainText("Achalda");
  await expect(prepared).not.toContainText("Ajuha");
  const response = page.waitForResponse(r => r.url().startsWith(endpoint) && r.url().includes("origin=2025-04-01"));
  await prepared.selectOption({ label: "Wheat · Agra · 2025-04-01" });
  await expect(page.getByLabel("Forecast origin")).toHaveValue("2025-04-01");
  const result = await response;
  const data = await result.json();
  expect(data).toMatchObject({
    series_id: series.series_id, model_name: "XGBoost", inference_mode: "replay",
    forecast_origin: "2025-04-01", interval: "P10-P90", current_price: 2450,
  });
  expect(result.headers()["cache-control"]).toBe("no-store");
  expect(data.forecast.map((p: { actual_price: number }) => p.actual_price)).toEqual([2450, 2520, 2530]);
  await expect(page.getByText(/Nominal 80%/)).toBeVisible();
  await expect(page.getByText(/Latest reported price on/)).toContainText("2025-04-01");
  for (const p of data.forecast) {
    const card = page.getByRole("article").filter({ hasText: p.date });
    await expect(card).toContainText(p.predicted_price.toLocaleString("en-IN", { maximumFractionDigits: 2 }));
    await expect(card).toContainText("Actual");
  }
  const chart = page.getByLabel("Observed prices and discrete forecast targets");
  await expect(chart.locator(".recharts-wrapper")).toBeVisible();
  await expect(chart.locator(".recharts-scatter").first().locator(".recharts-symbols")).toHaveCount(3);
  await expect(page.getByText(/95% CI/)).toHaveCount(0);
  if (process.env.REPLAY_SCREENSHOT) {
    await page.screenshot({ path: process.env.REPLAY_SCREENSHOT, fullPage: true });
  }
  await expect(page.getByText(/^(SELL|HOLD|Subscribe.*)$/)).toHaveCount(0);
  await page.getByRole("button", { name: "Live forecast" }).click();
  await expect(page.getByText(/Nominal 80%/)).toHaveCount(0);
  await expect(page.getByText(/Forecast model unavailable/)).toBeVisible();
  expect(writes).toBe(0);
});
