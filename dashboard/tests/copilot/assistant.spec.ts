import { expect, test, type Page } from "@playwright/test";
import { randomUUID, randomInt } from "node:crypto";

// Disposable loopback fixture only. Keep even ephemeral bearer credentials out of traces.
test.use({trace:"off"});
const api = process.env.PILOT_API_URL!;
test.beforeEach(async ({page,request}) => {
  test.setTimeout(100000);
  const state = await (await request.get(api+"/api/v1/assistant/status")).json();
  expect(state.provider).toBe("Scripted test double");
  const phone = String(randomInt(1000000000,9999999999));
  const data = {phone, password:randomUUID()};
  expect((await request.post(api+"/api/v1/auth/register",{data})).status()).toBe(201);
  const login = await request.post(api+"/api/v1/auth/login",{data});
  expect(login.status()).toBe(200);
  await page.addInitScript(({token,phone}) => {
    localStorage.setItem("auth_token",token);
    localStorage.setItem("auth_user",JSON.stringify({phone}));
  },{token:(await login.json()).access_token,phone});
});
async function capture(page: Page,name:string) {
  const prefix = process.env.COPILOT_SCREENSHOTS;
  if (prefix) await page.screenshot({path:prefix+"-"+name+".png",animations:"disabled"});
}
async function ask(page:Page, text?:string) {
  if (text) await page.getByLabel("Message AgriAI").fill(text);
  await page.getByLabel("Message AgriAI").press("Enter");
  await expect(page.getByRole("button",{name:"Clear conversation"})).toBeEnabled({timeout:20000});
}
test("structured chat uses real local documents and keeps mixed evidence separate", async ({page}) => {
  test.skip(process.env.COPILOT_RAG_TEST !== "1", "Needs the reviewed local index and structured test adapter");
  await page.setViewportSize({width:1280,height:960});
  await page.goto("/dashboard/assistant");
  await expect(page.getByText("Explore official guidance")).toBeVisible();
  await page.getByRole("button",{name:"How can a farmer register on eNAM?"}).click();
  await page.getByLabel("Send").click();
  await expect(page.getByText(/Searching agricultural documents|Checking relevant sources/)).toBeVisible({timeout:15000});
  await capture(page,"stream");
  await expect(page.getByRole("button",{name:"Source 1"})).toBeVisible({timeout:20000});
  await page.getByRole("button",{name:"Source 1"}).click();
  await expect(page.locator("blockquote")).toContainText("Farmer");
  await expect(page.getByRole("link",{name:"Open official source"})).toHaveAttribute("href","https://enam.gov.in/resources/registration-guideline");
  await expect(page.getByText("Undated document")).toBeVisible();
  await capture(page,"registration");
  await ask(page,"Explain that in Hindi.");
  await expect(page.getByText(/किसान के लिए पंजीकरण/)).toBeVisible();
  await page.getByLabel("Clear conversation").click();
  await ask(page,"Explain eNAM assaying and show the wheat price in Agra on 1 April 2025.");
  await expect(page.getByTestId("card-price")).toContainText("₹2,450.00/q");
  await page.getByRole("button",{name:"Source 1"}).click();
  await expect(page.locator("blockquote")).toContainText("Quality Assaying lab");
  await capture(page,"mixed");
  await page.getByLabel("Clear conversation").click();
  await page.setViewportSize({width:390,height:844});
  await ask(page,"ई-नाम पर उपज की गुणवत्ता की जाँच कहाँ होती है?");
  await page.getByRole("button",{name:"स्रोत 1"}).click();
  await expect(page.getByRole("link",{name:"आधिकारिक स्रोत खोलें"})).toBeVisible();
  expect(await page.evaluate(() => document.body.scrollWidth <= innerWidth)).toBeTruthy();
  await capture(page,"mobile");
  await page.getByLabel("Clear conversation").click();
  await ask(page,"How was FIFO used in foodgrain storage?");
  await expect(page.getByText(/Historical document · 2013-08-19/)).toBeVisible();
  await ask(page,"What is the current MSP amount for wheat?");
  await expect(page.getByText(/cannot confirm current rules/)).toBeVisible();
  await expect(page.locator("details")).toHaveCount(1);
  await capture(page,"freshness");
});
test("authenticated streaming history, forecast, language and clear", async ({page,context}) => {
  await context.grantPermissions(["clipboard-read","clipboard-write"]);
  await page.setViewportSize({width:1280,height:1000});
  await page.goto("/dashboard/assistant");
  await expect(page.getByText(/Scripted test double configured/)).toBeVisible();
  await capture(page,"welcome");
  const input = page.getByLabel("Message AgriAI");
  await input.fill("line");
  await input.press("Shift+Enter");
  await expect(input).toHaveValue("line\n");
  await ask(page,"Historical wheat prices in Agra on 2025-04-01");
  const history = page.getByTestId("card-history");
  await expect(history).toContainText("₹2,450.00/q");
  await expect(history.locator(".recharts-wrapper")).toBeVisible();
  await capture(page,"history");
  await ask(page,"What about the 30-day forecast?");
  await expect(page.getByTestId("card-forecast")).toContainText("₹2,556.09/q");
  await page.getByRole("button",{name:"Copy"}).last().click();
  await expect(page.getByText("Copied")).toBeVisible();
  expect(await page.evaluate(() => navigator.clipboard.readText())).toContain("causal-41-v1");
  const cleared = page.waitForResponse(r => r.request().method() === "DELETE");
  await page.getByLabel("Clear conversation").click();
  expect((await cleared).status()).toBe(204);
  await expect(history).toHaveCount(0);
  await page.setViewportSize({width:390,height:844});
  await ask(page,"आगरा में गेहूं का भाव क्या था?");
  await expect(page.getByTestId("card-price")).toContainText("पुराना भाव");
  expect(await page.evaluate(() => document.body.scrollWidth <= innerWidth)).toBeTruthy();
  await capture(page,"hindi");
});
test("dashboard handoff re-fetches the frozen replay, scenario, break-even and what-if", async ({page,request}) => {
  await page.setViewportSize({width:1300,height:1100});
  const list = await (await request.get(api+"/api/v1/markets?crop=Wheat&mandi=Agra")).json();
  const id = list.find((m:{variety:string}) => m.variety === "Dara").series_id;
  await page.goto("/dashboard/Wheat/Agra?series_id="+id+"&replay=2025-04-01");
  await page.getByRole("button",{name:"Ask AgriAI"}).click({timeout:25000});
  await expect(page.getByLabel("Message AgriAI")).toHaveValue(/historical 30-day forecast/);
  await ask(page);
  await expect(page.getByTestId("card-forecast")).toContainText("Historical XGBoost replay",{timeout:20000});
  await capture(page,"replay");
  await page.goto("/dashboard/decisions?series_id="+id+"&origin=2025-04-01");
  await page.getByLabel("Storage (₹/q/month)").fill("50");
  await page.getByText("Selling expenses",{exact:true}).click();
  await page.getByLabel("Future Transport (₹)").fill("500");
  await expect(page.getByTestId("net-difference")).toContainText("+₹621.80",{timeout:20000});
  await page.getByRole("button",{name:"Ask AgriAI"}).click();
  await expect(page.getByLabel("Message AgriAI")).toHaveValue(/selling simulation/);
  expect(page.url()).not.toContain("transport");
  await ask(page);
  await expect(page.getByTestId("card-simulation")).toContainText("₹49,621.80");
  await expect(page.getByTestId("card-break_even")).toContainText("₹2,525.00/q");
  await capture(page,"scenario");
  await page.goto("/dashboard/decisions?series_id="+id+"&origin=2025-04-01");
  await page.getByRole("button",{name:"What-if Analysis"}).click();
  await page.getByLabel("Hypothetical future price (₹/q)").fill("2600");
  await page.getByRole("button",{name:"Ask AgriAI"}).click();
  await expect(page.getByLabel("Message AgriAI")).toHaveValue(/hypothetical/);
  await ask(page);
  await expect(page.getByTestId("card-simulation")).toContainText("User hypothetical");
  await expect(page.getByTestId("card-simulation")).toContainText("₹52,000.00");
});
test("stop a pending turn and retry a failed stream safely",async ({page}) => {
  await page.goto("/dashboard/assistant");
  await expect(page.getByText(/Scripted test double configured/)).toBeVisible();
  await page.getByLabel("Message AgriAI").fill("Slow lookup");
  await page.getByLabel("Send").click();
  await expect(page.getByText(/Generating response/)).toBeVisible();
  await page.getByLabel("Stop generation").click();
  await expect(page.getByText(/Generation stopped/)).toBeVisible();
  await ask(page,"Retry lookup "+randomUUID().replace(/[0-9]/g,"x"));
  await page.getByRole("button",{name:"Retry"}).click();
  await expect(page.getByText(/Choose a crop/)).toBeVisible();
});
test("quoted mandi comparison and crop dashboard open authoritative cards", async ({page,request}) => {
  const list = await (await request.get(api+"/api/v1/markets?crop=Wheat&mandi=Agra")).json();
  const id = list.find((m:{variety:string}) => m.variety === "Dara").series_id;
  await page.goto("/dashboard/Wheat/Agra?series_id="+id);
  await page.getByRole("button",{name:"Ask AgriAI"}).click();
  await expect(page.getByLabel("Message AgriAI")).toHaveValue(/historical prices/);
  await ask(page);
  await expect(page.getByTestId("card-history")).toContainText("Agra");
  await page.goto("/dashboard/decisions?series_id="+id+"&origin=2025-04-01");
  await page.getByRole("button",{name:"Mandi Comparison"}).click();
  const selector = page.getByLabel("Add a comparable mandi");
  const peer = await selector.locator("option").filter({hasText:"Ajuha ·"}).first().getAttribute("value");
  await selector.selectOption(peer!);
  await page.getByLabel("Agra Transport (₹)").fill("0");
  await page.getByLabel("Ajuha Transport (₹)").fill("600");
  await expect(page.getByRole("row",{name:/Ajuha/})).toContainText("₹50,400");
  await page.getByRole("button",{name:"Ask AgriAI"}).click();
  await expect(page.getByLabel("Message AgriAI")).toHaveValue(/Compare matching/);
  await ask(page);
  await expect(page.getByTestId("card-comparison")).toContainText("₹50,400.00");
  await capture(page,"comparison");
});

test("passive status distinguishes configuration, verification and failures", async ({page}) => {
  let state = "configured";
  let posts = 0;
  page.on("request", r => { if (r.method() === "POST" && r.url().includes("/assistant/chat")) posts++; });
  // Controlled status payloads. Never send a provider request from this UI state test.
  await page.route("**/api/v1/assistant/status", route => route.fulfill({
    json:{status:state,provider:"groq",available:["verified","configured"].includes(state)},
  }));
  for (const [code,label] of [
    ["configured","groq configured · connectivity unverified"],["verified","Provider connectivity verified"],
    ["rate_limited","Provider rate limit reached"],["auth_failed","Provider authentication failed"],
    ["unavailable","Provider unavailable"],["disabled","AI disabled"],
  ]) {
    state = code;
    await page.goto("/dashboard/assistant");
    await expect(page.getByTestId("provider-state")).toHaveText(label);
    await page.getByLabel("Message AgriAI").fill("Check");
    await expect(page.getByLabel("Send")).toBeEnabled({enabled:["configured","verified"].includes(state)});
  }
  expect(posts).toBe(0);
});

test("Hinglish question reaches real history through the scripted provider", async ({page}) => {
  await page.setViewportSize({width:390,height:844});
  await page.goto("/dashboard/assistant");
  await expect(page.getByText(/Scripted test double configured/)).toBeVisible();
  await ask(page,"Agra mandi mein gehun ka historical price batao.");
  await expect(page.getByTestId("card-history")).toContainText("Purane bhav");
  await expect(page.getByText(/mandi mein Wheat ka bhav/)).toBeVisible();
  expect(await page.evaluate(() => document.body.scrollWidth <= innerWidth)).toBeTruthy();
  await capture(page,"hinglish");
});
