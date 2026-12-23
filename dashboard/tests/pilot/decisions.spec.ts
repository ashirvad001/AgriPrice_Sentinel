import { expect, test, type Page } from "@playwright/test";

// Real loopback HTTP, existing archived data and separately pinned research weights only.
async function capture(page: Page, view: string) {
  if (process.env.DECISION_SCREENSHOTS) {
    await page.screenshot({ path: process.env.DECISION_SCREENSHOTS+"-"+view+".png", fullPage: true, animations: "disabled" });
  }
}

test("genuine historical decisions, manual prices and selected mandi quotes", async ({page,request}) => {
  test.setTimeout(120000);
  const api = process.env.PILOT_API_URL!;
  const origins = await request.get(api+"/api/v1/decisions/origins");
  expect(origins.ok()).toBeTruthy();
  const window = (await origins.json()).windows.find((w: {market:{crop:string;mandi:string}}) =>
    w.market.crop === "Wheat" && w.market.mandi === "Agra");
  expect(window.origins).toContain("2025-04-01");
  const id = window.market.series_id;
  await page.setViewportSize({width:1440,height:1024});
  await page.goto("/dashboard/Wheat/Agra?series_id="+id+"&replay=2025-04-01");
  await page.getByRole("link",{name:"Decision Assistant"}).click();
  await expect(page.getByText("Historical simulation — not current selling advice.")).toBeVisible();
  await expect(page.getByLabel("Forecast origin")).toHaveValue("2025-04-01");
  await expect(page.getByTestId("origin-net")).toHaveText("₹49,000", {timeout:20000});
  await page.getByLabel("Storage (₹/q/month)").fill("50");
  await page.getByText("Selling expenses",{exact:true}).click();
  const forecast = page.waitForResponse(r => r.url() === api+"/api/v1/decisions/simulate"
    && r.request().method() === "POST" && r.request().postDataJSON().future.transport_inr === "500");
  await page.getByLabel("Future Transport (₹)").fill("500");
  const response = await forecast;
  expect(response.status()).toBe(200);
  const data = await response.json();
  expect(data).toMatchObject({
    status:"historical_only", active_advice:false, inference_mode:"historical_research",
    model_version:"causal-41-v1/relative", target_date:"2025-05-01",
    market:{series_id:id,source:"agmarknet-parquet",date:"2025-04-01"},
    estimate:{now:{net_inr:"49000.00"},future:{price_per_q:"2556.09",net_inr:"49621.80"},
      break_even_per_q:"2525.00",difference_inr:"621.80",higher_net:"future"},
    subsequent:{difference_inr:"-1500.00"},
  });
  expect(data).not.toHaveProperty("confidence");
  await expect(page.getByTestId("net-difference")).toContainText("+₹621.80");
  await expect(page.getByTestId("actual")).toContainText("₹47,500");
  await page.getByText("Selling expenses",{exact:true}).click();
  await capture(page,"simulator");
  await page.getByText("Expense breakdown & formulas").click();
  await expect(page.getByRole("row",{name:/Storage/})).toContainText("₹1,000");
  await page.getByRole("button",{name:"90 days"}).click();
  await expect(page.getByTestId("actual")).toContainText("30 Jun 2025");
  await page.getByRole("button",{name:"What-if Analysis"}).click();
  await page.getByLabel("Hypothetical future price (₹/q)").fill("2600");
  await page.getByLabel("Storage (₹/q/month)").fill("50");
  await expect(page.getByTestId("later-net")).toHaveText("₹51,000");
  await page.getByText("Save scenario for comparison").click();
  await page.getByLabel("Storage loss (%)").fill("2");
  await expect(page.getByTestId("later-net")).toHaveText("₹49,960");
  await expect(page.getByTestId("actual")).toHaveCount(0);
  await expect(page.getByLabel("Hypothetical price sensitivity").locator(".recharts-line-curve")).toBeVisible();
  await capture(page,"what-if");
  await page.getByText("Restore scenario").click();
  await expect(page.getByTestId("later-net")).toHaveText("₹51,000");
  await page.getByRole("button",{name:"Reset"}).click();
  await expect(page.getByTestId("later-net")).toHaveCount(0);
  await page.getByRole("button",{name:"Mandi Comparison"}).click();
  const selector = page.getByLabel("Add a comparable mandi");
  for (const market of ["Achalda","Ajuha"]) {
    const value = await selector.locator("option").filter({hasText:market+" ·"}).first().getAttribute("value");
    await selector.selectOption(value!);
  }
  await page.getByLabel("Agra Transport (₹)").fill("0");
  await expect(page.getByRole("row",{name:/Agra/})).not.toContainText("#1");
  await page.getByLabel("Achalda Transport (₹)").fill("500");
  await page.getByLabel("Ajuha Transport (₹)").fill("600");
  await expect(page.getByRole("row",{name:/Ajuha/})).toContainText("#1");
  await expect(page.getByRole("row",{name:/Ajuha/})).toContainText("₹50,400");
  await expect(page.getByLabel("Observed prices per quintal").locator(".recharts-bar")).toBeVisible();
  await capture(page,"mandis");
  await page.getByLabel("Ajuha Transport (₹)").fill("3000");
  await expect(page.getByRole("row",{name:/Agra/})).toContainText("#1");
  await page.getByText("Check live markets").click();
  await expect(page.getByText(/No fresh, verified live prices/)).toBeVisible();
  await expect(page.getByRole("table")).toHaveCount(0);
  await page.getByRole("button",{name:"Selling Simulator"}).click();
  await page.setViewportSize({width:390,height:844});
  await expect(page.getByTestId("origin-net")).toBeVisible();
  await page.getByLabel("Storage (₹/q/month)").fill("50");
  await expect(page.getByTestId("later-net")).toHaveText("₹50,121.80");
  await expect(page.getByText(/^(SELL|HOLD|Subscribe.*)$/)).toHaveCount(0);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBeTruthy();
  await capture(page,"mobile");
});
