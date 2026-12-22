import { test, expect, type Page } from "@playwright/test";

const market = "/dashboard/Wheat/Indore";
const date = (offset = 0) => new Date(Date.now() + offset * 86400000).toISOString().slice(0, 10);

function forecast() {
  return {
    crop: "Wheat", mandi: "Indore", horizon_days: 30, current_price: 2300, msp: 2200,
    avg_predicted_price: 2486, recommendation: "SELL", recommendation_reason: "Test model signal",
    generated_at: new Date().toISOString(), forecast_source: "model",
    forecast: Array.from({ length: 30 }, (_, i) => ({
      date: date(i + 1), predicted_price: 2486, lower_bound: 2400, upper_bound: 2590,
    })),
  };
}

async function history(page: Page, daysAgo?: number) {
  const prices = daysAgo == null ? [] : [{
    date: date(-daysAgo), modal_price: 2300, min_price: null, max_price: null, mandi: "Indore",
  }];
  await page.route("**/api/v1/prices/**", route => route.fulfill({
    json: { crop: "Wheat", mandi: "Indore", days_requested: 365, total_records: prices.length, prices },
  }));
}

test.beforeEach(async ({ page }) => {
  // No test should rely on the user's actual API, WebSocket or account.
  await page.routeWebSocket("**/ws/prices/**", () => {});
  await page.route("**/api/v1/**", route => route.abort("connectionrefused"));
  await page.route("**/api/v1/shap/**", route => route.fulfill({ json: [] }));
});

test("homepage renders its crop choices without inventing offline results", async ({ page }) => {
  await page.goto("/");
  await expect(page).toHaveTitle(/AgriPrice Sentinel/i);
  await expect(page.getByRole("heading", { level: 1 })).toContainText("Smart Crop Price Insights");
  await expect(page.getByText(/Wheat price trend/i)).toBeVisible();
  await expect(page.getByText(/Backend unavailable/).first()).toBeVisible();
  await expect(page.locator("body")).not.toContainText("₹2,450");
  await expect(page.locator("body")).not.toContainText("Price above MSP!");
});

test("dashboard renders real model-shaped results and empty history independently", async ({ page }) => {
  await history(page);
  await page.route("**/api/v1/forecast/**", route => route.fulfill({
    json: { ...forecast(), current_price: 2000, msp: null, recommendation: "HOLD" },
  }));
  await page.goto(market);
  await expect(page.getByRole("heading", { name: /Wheat Price Forecast/ })).toBeVisible();
  await expect(page.getByText("No historical data for this market.")).toBeVisible();
  await expect(page.getByText("Test model signal")).toHaveCount(0);
  await expect(page.getByText(/Latest price/)).toContainText("N/A");
  await expect(page.getByText(/^(SELL|HOLD)$/)).toHaveCount(0);
  await expect(page.getByText("No SHAP Data")).toBeVisible();
  await expect(page.locator("body")).not.toContainText("directional accuracy");
  await expect(page.locator("body")).not.toContainText("MSP ₹");
});

test("unavailable backend and legacy demo storage cannot produce a forecast", async ({ page }) => {
  await page.addInitScript(() => {
    localStorage.setItem("demoMode", "true");
    localStorage.setItem("demo_predictions", '[{"predicted_price":98765}]');
    localStorage.setItem("auth_token", "demo_token_placeholder");
  });
  await page.route("**/api/v1/shap/**", route => route.abort());
  await page.goto(market);
  await expect(page.getByText(/Backend unavailable/)).toHaveCount(3);
  await expect(page.getByRole("button", { name: "Retry forecast" })).toBeEnabled();
  await expect(page.getByRole("button", { name: "Subscribe to Alerts" })).toBeDisabled();
  await expect(page.getByText(/^(SELL|HOLD)$/)).toHaveCount(0);
  await expect(page.getByText("Demo profile · API data only")).toHaveCount(0);
  await expect(page.locator("body")).not.toContainText("98,765");
  await expect(page.locator(".recharts-wrapper")).toHaveCount(0);
});

test("503 keeps history visible and retries the selected model without reloading", async ({ page }) => {
  await history(page, 0);
  let attempts = 0;
  await page.route("**/api/v1/forecast/**", route => ++attempts === 1
    ? route.fulfill({ status: 503, json: { detail: "Model unavailable" } })
    : route.fulfill({ json: forecast() }));
  await page.goto(market);
  await expect(page.getByText(/Forecast model unavailable/)).toBeVisible();
  await expect(page.getByRole("heading", { name: /Wheat Price History/ })).toBeVisible();
  await expect(page.getByText(/^(SELL|HOLD)$/)).toHaveCount(0);
  await page.getByRole("button", { name: "Retry forecast" }).click();
  await expect(page.getByText("Test model signal")).toBeVisible();
  expect(attempts).toBe(2);
});

test("non-model responses and unavailable horizons never show advice", async ({ page }) => {
  await history(page);
  await page.route("**/api/v1/forecast/**", route => route.fulfill({
    json: { ...forecast(), forecast_source: "synthetic" },
  }));
  await page.goto(market);
  await expect(page.getByText(/API returned unexpected data/)).toBeVisible();
  await expect(page.getByText("Test model signal")).toHaveCount(0);
  await page.route("**/api/v1/forecast/**", route => route.fulfill({ status: 500 }));
  await page.getByRole("button", { name: "60d" }).click();
  await expect(page.getByText(/Forecast request failed.*500/)).toBeVisible();
  await expect(page.getByText(/^(SELL|HOLD)$/)).toHaveCount(0);
});

test("stale market observations suppress advice", async ({ page }) => {
  await history(page, 20);
  await page.route("**/api/v1/forecast/**", route => route.fulfill({ json: forecast() }));
  await page.goto(market);
  await expect(page.getByText(/Stale market data/)).toBeVisible();
  await expect(page.getByText(/Wheat Price Forecast/)).toBeVisible();
  await expect(page.getByText(/^(SELL|HOLD)$/)).toHaveCount(0);
});

test("a stale forecast never presents selling advice", async ({ page }) => {
  await history(page, 0);
  await page.route("**/api/v1/forecast/**", route => route.fulfill({
    json: { ...forecast(), generated_at: date(-2) + "T00:00:00Z" },
  }));
  await page.goto(market);
  await expect(page.getByText(/Stale forecast/)).toBeVisible();
  await expect(page.getByText(/^(SELL|HOLD)$/)).toHaveCount(0);
  await expect(page.getByText("Test model signal")).toHaveCount(0);
});

test("only matching observed stream prices appear during a model outage", async ({ page, baseURL }) => {
  let streamUrl = "";
  await page.routeWebSocket("**/ws/prices/**", socket => {
    streamUrl = socket.url();
    socket.send(JSON.stringify(forecast()));
    const observed = { crop: "Wheat", mandi: "Indore Mandi", timestamp: new Date().toISOString(),
      modal_price: 2567, recommendation: "HOLD" };
    socket.send(JSON.stringify(observed));
    socket.send(JSON.stringify({ ...observed, crop: "Rice", modal_price: 1111 }));
  });
  const rest = page.waitForRequest("**/api/v1/forecast/**");
  await page.goto(market + "%20Mandi");
  await expect(page.getByText(/Latest price/)).toContainText("₹2567");
  await expect(page.getByText(/^(SELL|HOLD)$/)).toHaveCount(0);
  expect((await rest).url()).toBe(baseURL + "/api/v1/forecast/Wheat/Indore%20Mandi?horizon=30");
  expect(streamUrl).toBe(baseURL!.replace(/^http/, "ws") + "/ws/prices/Wheat/Indore%20Mandi");
});

test("preview is opt-in, labelled and cannot subscribe", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Preview with demo profile" }).click();
  await expect(page.getByText("Demo profile · API data only")).toBeVisible();
  await expect(page.getByRole("button", { name: "Subscribe to Alerts" })).toBeDisabled();
  await page.getByTitle("Exit demo mode").click();
  await expect(page.getByText("Demo profile · API data only")).toHaveCount(0);
  await expect(page.getByRole("heading", { level: 1 })).toContainText("Smart Crop Price Insights");
});

test("loading is visible and a failed refresh clears the previous model output", async ({ page }) => {
  await history(page, 0);
  let release!: () => void;
  const gate = new Promise<void>(resolve => { release = resolve; });
  await page.route("**/api/v1/forecast/**", async route => {
    await gate;
    await route.fulfill({ json: { ...forecast(), generated_at: date(-2) + "T00:00:00Z" } });
  });
  await page.goto(market);
  await expect(page.getByText("Loading forecast…", { exact: true })).toBeVisible();
  release();
  await expect(page.getByText(/Stale forecast/)).toBeVisible();
  await expect(page.getByRole("heading", { name: /Wheat Price Forecast/ })).toBeVisible();
  await page.route("**/api/v1/forecast/**", route => route.abort());
  await page.getByRole("button", { name: "Retry forecast" }).click();
  await expect(page.getByText(/Backend unavailable/)).toBeVisible();
  await expect(page.getByRole("heading", { name: /Wheat Price History/ })).toBeVisible();
  await expect(page.getByText(/^(SELL|HOLD)$/)).toHaveCount(0);
});

test("ambiguous markets require a district and never display a different series", async ({ page }) => {
  const catalog = ["Central", "South"].map((district, i) => ({
    crop: "Wheat", state: "Punjab", district, mandi: "Indore", variety: "", grade: "",
    series_id: String(i).repeat(64), unit: "INR/quintal", freshness: "today",
    source: "agmarknet-parquet", last_observation_date: date(),
  }));
  await page.route("**/api/v1/markets**", route => route.fulfill({ json: catalog }));
  await page.route("**/api/v1/prices/**", route => {
    const id = new URL(route.request().url()).searchParams.get("series_id");
    if (!id) return route.fulfill({ status: 409 });
    return route.fulfill({ json: {
      ...catalog[1], days_requested: 365, total_records: 1,
      prices: [{ date: date(), modal_price: 1100, min_price: 1000, max_price: 1200, mandi: "Indore" }],
    } });
  });
  await page.goto(market);
  await expect(page.getByText(/Multiple markets or varieties/)).toBeVisible();
  await page.getByRole("combobox", { name: "Commodity" }).selectOption("Wheat");
  await expect(page.getByText(/API returned unexpected data/)).toBeVisible();
  await expect(page.getByText(/Latest price/)).toContainText("N/A");
  await page.getByRole("combobox", { name: "Mandi and variety" }).selectOption(catalog[1].series_id);
  await expect(page.getByText(/Latest reported price on/)).toContainText("₹1,100");
  await expect(page.getByText("South · Punjab", { exact: true })).toBeVisible();
});
