import { createRequire } from "node:module";
import { mkdir } from "node:fs/promises";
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
const output = "../.ruff_cache/dashboard-redesign";
await mkdir(output, { recursive: true });
const errors = [],
  requests = [];
const context = await browser.newContext({
  viewport: { width: 1600, height: 1100 },
  locale: "ru-RU",
  timezoneId: "Asia/Irkutsk",
});
const page = await context.newPage();
page.on("pageerror", (error) => errors.push(error.message));
page.on("request", (request) => {
  if (new URL(request.url()).pathname === "/api/dashboard")
    requests.push(request.url());
});
const ready = () =>
  page.locator(".update-meta").filter({ hasText: "Данные получены" }).waitFor();
const screenshot = (name) =>
  page.screenshot({ path: `${output}/${name}.png`, fullPage: true });
try {
  await page.goto("http://127.0.0.1:5173/?tpp=n-itec&ka=7&tab=overview");
  await ready();
  await page.locator(".attention-panel").waitFor();
  assert.equal(await page.locator(".app-brand svg").count(), 0);
  assert.equal(
    await page.locator(".app-brand strong").textContent(),
    "Цифровой двойник",
  );
  assert.equal(await page.getByText("Работа", { exact: true }).count(), 0);
  assert.equal(await page.locator(".assessment-coverage").count(), 0);
  assert(!(await page.locator(".worst-status").textContent()).includes("×"));
  const alignment = await page.evaluate(() => {
    const center = (node) => {
      const r = node.getBoundingClientRect();
      return r.y + r.height / 2;
    };
    const work = document.querySelector(
      ".equipment-status-strip .operating-state",
    );
    const rootDelta = Math.abs(
      center(work.querySelector(".operating-mode-dot")) -
        center(work.querySelector(".operating-state-label")),
    );
    const valueDelta = Math.abs(
      center(work) - center(document.querySelector(".health-status > strong")),
    );
    const tileDeltas = [...document.querySelectorAll(".boiler-mode")].map(
      (node) =>
        Math.abs(
          center(node.querySelector("i")) -
            center(node.querySelector(".boiler-mode-text")),
        ),
    );
    return { rootDelta, valueDelta, tileDeltas };
  });
  assert(
    alignment.rootDelta < 1 &&
      alignment.valueDelta < 1 &&
      alignment.tileDeltas.every((delta) => delta < 1),
    JSON.stringify(alignment),
  );
  assert.equal(
    await page.locator(".overview-content table").count(),
    0,
    "The overview is for model outputs, not a KPI table",
  );
  assert.equal(
    await page.locator(".boiler-schematic").count(),
    0,
    "No boiler diagram",
  );
  assert.equal(await page.locator(".boiler-tile").count(), 8);
  assert.equal(
    await page.locator(".boiler-tile.active").getAttribute("aria-label"),
    "Выбрать К-7",
  );
  assert.equal(
    await page.getByText("Тестовые данные", { exact: true }).count(),
    1,
  );
  assert.equal(
    await page.evaluate(() =>
      /\p{Extended_Pictographic}/u.test(document.body.innerText),
    ),
    false,
  );
  assert(
    (await page.locator(".history-hit").last().textContent()).includes("12:00"),
    "Series must end at the selected hour",
  );
  await screenshot("overview");

  // A valid date is applied automatically once editing pauses; no extra button.
  const beforeDate = requests.length;
  await page.getByLabel("Дата и время оценки").fill("2026-11-10T06:00");
  await page.waitForTimeout(100);
  assert.equal(requests.length, beforeDate);
  let response = page.waitForResponse(
    (res) =>
      new URL(res.url()).pathname === "/api/dashboard" &&
      new URL(res.url()).searchParams.get("at") === "2026-11-10T06:00",
  );
  assert.equal(
    await page.getByRole("button", { name: "Показать", exact: true }).count(),
    0,
  );
  await response;
  await ready();
  assert(
    (await page.locator(".history-hit").last().textContent()).includes("06:00"),
  );
  assert.equal(new URL(page.url()).searchParams.get("at"), "2026-11-10T06:00");
  response = page.waitForResponse(
    (res) =>
      new URL(res.url()).pathname === "/api/dashboard" &&
      !new URL(res.url()).searchParams.has("at"),
  );
  await page
    .getByRole("button", { name: "Последние данные", exact: true })
    .click();
  await response;
  await ready();

  // Expert actions remain connected to the selected sensor and observation.
  await page.locator(".attention-item").first().click();
  await page.getByRole("dialog").waitFor();
  await page
    .getByRole("heading", { name: "Связанное оборудование", exact: true })
    .waitFor();
  const expert = page.getByRole("region", { name: "Экспертная проверка" });
  await expert.getByText(/Тестовый режим/).waitFor();
  await screenshot("parameter-detail");
  await expert
    .getByRole("button", { name: "Опровергнуть тревогу", exact: true })
    .click();
  await expert
    .getByLabel("Комментарий эксперта")
    .fill("Проверка нового интерфейса: штатная работа");
  await expert
    .getByRole("button", { name: "Сохранить решение", exact: true })
    .click();
  await expert
    .getByText("Тестовое решение сохранено.", { exact: true })
    .waitFor();
  await expert.getByText("Тревога опровергнута", { exact: true }).waitFor();
  await page.keyboard.press("Escape");
  await page.getByRole("button", { name: /^Предупреждения/ }).click();
  assert.equal(await page.getByText("Тип сигнала", { exact: true }).count(), 0);
  const rejected = page.locator(".rejected-parameters");
  await rejected.locator("summary").click();
  await rejected
    .getByRole("button", { name: /Пересмотреть решение/ })
    .first()
    .click();
  await expert
    .getByRole("button", { name: "Отменить опровержение", exact: true })
    .click();
  await expert.getByText("Опровержение отменено", { exact: true }).waitFor();
  assert.equal(
    await expert.getByText("Проблема подтверждена", { exact: true }).count(),
    0,
  );
  await page.keyboard.press("Escape");
  await ready();
  assert.equal(await page.locator(".rejected-list > button").count(), 0);
  await page.getByRole("button", { name: "Обзор", exact: true }).click();
  await page.locator(".attention-item").first().click();
  await expert
    .getByRole("button", { name: "Подтвердить проблему", exact: true })
    .click();
  await expert.getByLabel("Тип проблемы").selectOption("sensor_fault");
  await expert
    .getByRole("button", { name: "Сохранить решение", exact: true })
    .click();
  await expert.getByText("Проблема подтверждена", { exact: true }).waitFor();
  await page.keyboard.press("Escape");
  await ready();

  await page.getByRole("button", { name: /^Параметры/ }).click();
  await page.locator(".parameters-panel tbody tr").first().waitFor();
  await screenshot("parameters");
  const colours = () =>
    page.evaluate(() =>
      ["body", ".app-shell", ".parameters-panel", ".search-field input"].map(
        (s) => getComputedStyle(document.querySelector(s)).backgroundColor,
      ),
    );
  const before = await colours();
  await page
    .getByRole("searchbox", { name: "Поиск параметра" })
    .fill("мельницы");
  assert(
    (await page.locator(".parameters-panel tbody tr").allTextContents()).every(
      (row) => /мельниц/i.test(row),
    ),
  );
  assert.deepEqual(
    await colours(),
    before,
    "Search must not change page colours",
  );
  await page.getByRole("button", { name: "Сбросить", exact: true }).click();
  for (const [direction, count] of [
    ["increasing", 44],
    ["decreasing", 24],
    ["stable", 148],
  ]) {
    await page
      .locator(`.parameters-panel .trend-summary-item.${direction}`)
      .click();
    assert.equal(
      await page.locator(".parameters-panel tbody tr").count(),
      count,
    );
  }
  await page.getByRole("button", { name: "Обзор", exact: true }).click();
  await page.locator(".category-card").filter({ hasText: "Токи" }).click();
  assert.equal(await page.locator(".parameters-panel tbody tr").count(), 28);
  assert(
    (await page.locator(".parameters-panel tbody tr").allTextContents()).every(
      (t) => t.includes("Токи"),
    ),
  );
  await page.getByRole("button", { name: "Сбросить", exact: true }).click();
  await page.getByRole("button", { name: "Карточки", exact: true }).click();
  assert.equal(await page.locator(".sensor-card").count(), 226);
  await screenshot("cards");
  await page.getByRole("button", { name: /^Предупреждения/ }).click();
  await page.locator(".alert-equipment").first().waitFor();
  await screenshot("alerts");
  await page.getByRole("button", { name: "Все станции", exact: true }).click();
  await page.locator(".station-card").first().waitFor();
  await ready();
  await screenshot("fleet");
  assert.equal(
    await page.getByText("Диспетчерский обзор", { exact: true }).count(),
    0,
  );
  assert.equal(await page.locator(".boiler-strip").count(), 0);
  await page
    .getByRole("button", { name: "Открыть ТЭЦ-9, К-1", exact: true })
    .click();
  await page
    .getByRole("heading", { name: "Котлоагрегат К-1", exact: true })
    .waitFor();
  await ready();
  assert(
    (await page.locator(".equipment-status-strip").textContent()).includes(
      "Нет оценки",
    ),
    "A stopped boiler has no healthy risk assessment",
  );
  assert.equal(await page.locator(".history-panel .chart-empty").count(), 1);
  await screenshot("reserve");
  await page.getByRole("button", { name: "Выбрать К-3", exact: true }).click();
  await ready();
  await page
    .getByRole("heading", { name: "Котлоагрегат К-3", exact: true })
    .waitFor();
  assert.equal(new URL(page.url()).searchParams.get("ka"), "3");
  await page.getByRole("button", { name: "Включить светлую тему" }).click();
  await page.waitForTimeout(200);
  await screenshot("light");
  await page.getByRole("button", { name: "Включить тёмную тему" }).click();
  await page.waitForTimeout(200);
  await page.setViewportSize({ width: 390, height: 844 });
  await screenshot("mobile");
  assert(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
    "No page-wide horizontal overflow",
  );
  assert.deepEqual(errors, []);
  console.log(
    "PASS: model-focused overview, date application, expert decisions, equipment, filters, modes, themes and mobile layout",
  );
} finally {
  await browser.close();
}
