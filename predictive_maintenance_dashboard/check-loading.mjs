import { createRequire } from "node:module";
import assert from "node:assert/strict";
const require = createRequire(import.meta.url);
let chromium;
try {
  ({ chromium } = require("playwright"));
} catch {
  ({
    chromium,
  } = require("../dashboard/predictive_maintenance_dashboard/node_modules/playwright"));
}
const browser = await chromium.launch({
  headless: true,
  executablePath:
    process.env.CHROME_PATH ||
    "C:/Program Files/Google/Chrome/Application/chrome.exe",
});
const context = await browser.newContext({
  viewport: { width: 1600, height: 1100 },
  timezoneId: "Asia/Irkutsk",
});
const page = await context.newPage();
const errors = [],
  requests = [];
page.on("pageerror", (e) => errors.push(e.message));
page.on("request", (r) => {
  if (new URL(r.url()).pathname === "/api/dashboard") requests.push(r.url());
});
const ready = () =>
  page.locator(".unit-results:not(.is-refreshing) .attention-panel").waitFor();
const output = "../.ruff_cache/dashboard-redesign";
try {
  await page.route("**/api/dashboard?**", async (route) => {
    await new Promise((resolve) => setTimeout(resolve, 700));
    await route.continue();
  });
  const hour = new Date().getUTCMinutes() % 24;
  const at = `2026-10-19T${String(hour).padStart(2, "0")}:00`;
  await page.goto(
    `http://127.0.0.1:5173/?tpp=n-itec&ka=7&tab=overview&at=${at}`,
  );
  await page.locator(".dashboard-skeleton .skeleton-chart").waitFor();
  assert.equal(
    await page
      .locator(".dashboard-skeleton .equipment-status-strip > div")
      .count(),
    4,
  );
  await page.screenshot({
    path: `${output}/loading-blocks.png`,
    fullPage: true,
  });
  await ready();
  assert.equal(
    requests.length,
    1,
    "Only the selected dashboard should be requested",
  );
  await page.getByRole("button", { name: "Все станции", exact: true }).click();
  await page.locator(".fleet-boiler.is-calculating").first().waitFor();
  assert(
    (await page.locator(".fleet-boiler:not(.is-calculating)").count()) > 0,
  );
  assert(
    !(
      await page.locator(".fleet-boiler.is-calculating").first().textContent()
    ).includes("Риск не выявлен"),
  );
  await page.screenshot({
    path: `${output}/fleet-partial.png`,
    fullPage: true,
  });
  // Switching to a queued unit must start an interactive request immediately.
  await page
    .getByRole("button", { name: "Открыть ТЭЦ-9, К-5", exact: true })
    .click();
  await ready();
  assert(
    requests.some(
      (url) => url.includes("tpp_id=tec9") && url.includes("ka_id=5"),
    ),
  );
  assert.match(await page.locator(".page-heading h1").textContent(), /К-5/);
  // A late response from a previously selected unit must never replace this one.
  await page.getByRole("button", { name: "Выбрать К-3", exact: true }).click();
  await page.waitForTimeout(70);
  await page.getByRole("button", { name: "Выбрать К-2", exact: true }).click();
  await ready();
  await page.waitForTimeout(1700);
  assert.match(await page.locator(".page-heading h1").textContent(), /К-2/);
  assert.match(
    await page.locator(".equipment-status-strip").textContent(),
    /В работе/,
  );
  // Date changes retain the chart and veil each existing result block.
  const next = `2026-10-20T${String(hour).padStart(2, "0")}:00`;
  await page.locator('input[type="datetime-local"]').fill(next);
  await page.locator(".unit-results.is-refreshing").waitFor();
  assert.equal(await page.locator(".history-panel").count(), 1);
  await page.screenshot({
    path: `${output}/refresh-blocks.png`,
    fullPage: true,
  });
  await ready();
  assert(requests.at(-1).includes("2026-10-20"));
  assert.deepEqual(errors, []);
  console.log(
    "PASS: selected-first loading, partial fleet, no browser prefetch storm, promotion, stale-response protection and per-block refresh",
  );
} finally {
  await context.close();
  await browser.close();
}
