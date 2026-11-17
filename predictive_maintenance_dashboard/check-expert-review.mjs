// Development-only browser check; does not create dist or access a live database.
import { build } from 'esbuild';
import { createRequire } from 'node:module';
import { existsSync } from 'node:fs';
import http from 'node:http';
import assert from 'node:assert/strict';
const require = createRequire(import.meta.url);
let chromium;
try { ({ chromium } = require('playwright')); }
catch { ({ chromium } = require('../dashboard/predictive_maintenance_dashboard/node_modules/playwright')); }
const built = await build({ stdin: { contents: `import React from 'react';import{createRoot}from'react-dom/client';import App from './App.jsx';createRoot(document.getElementById('root')).render(<App/>);`, resolveDir: process.cwd() + '/src', loader: 'jsx' }, bundle: true, write: false, outfile: 'app.js', format: 'esm', define: { 'import.meta.env': '{}' } });
const assets = Object.fromEntries(built.outputFiles.map(f => [f.path.split(/[\\/]/).at(-1), f.text]));
let review = null, failWrite = false, canReview = true;
const requests = [];
const parameter = () => ({ name: 'Температура двигателя', column: 'temp', type: 'numeric', category: 'Temperature', categoryLabel: 'Температура', current: 120, unit: '°C', min: 70, max: 125,
  riskLevel: review?.decision === 'rejected' ? 'N' : 'B', rawRiskLevel: 'B', riskScore: 2.4,
  alarmSuppressed: review?.decision === 'rejected', expertReview: review, observations: [{ f_id: 10, observation_id: 100, equipment_name: 'Двигатель А' }, { f_id: 20, observation_id: 200, equipment_name: 'Вентилятор' }],
  equipment: [{ name: 'Двигатель А', code: 'M1' }], model: { evaluated: true, contributionPct:55.5 }, norm: { label: '80–100' },
  riskReasons:['вклад в отклонение котла 55,5%'],recommendation:'Проверить оборудование: Двигатель А.',
  sparkline: [90, 100, 120], trendDirection: 'increasing', changePct: 20, timeline: [], asOf: '2025-10-01T12:00:00' });
function payload() {
  const p = parameter();
  return { overview: { equipmentName: 'К-5', tppName: 'ТЭЦ', modelAccuracy: .84, modelAccuracyMetric: 'precision',
    asOf: p.asOf, operatingState: 'working', operatingStateLabel: 'Работа', storage: { status: 'ok' } },
    summary: { healthScore: 40, totalParameters: 1, byRisk: { [p.riskLevel]: 1 }, suppressedCount: p.alarmSuppressed ? 1 : 0,
      byCategory: [], states: [], frozen: [], missing: [], unavailable: [], healthSeries: [] },
    parameters: { [p.name]: p }, kpis: [], alerts: p.alarmSuppressed ? [] : [{ id: 'a', kind: 'sensor', column: 'temp', parameter: p.name, active: true, riskLevel: 'B', category: 'Temperature', message: 'Отклонение', reasons: [], sensors: [] }] };
}
const server = http.createServer(async (req, res) => {
  if (req.url.startsWith('/api/')) {
    res.setHeader('Content-Type', 'application/json');
    if (req.url.startsWith('/api/expert-review-capabilities')) return res.end(JSON.stringify({ canReview, reason: canReview ? null : 'Экспертная проверка временно недоступна' }));
    if (req.url === '/api/expert-reviews') {
      let body = ''; for await (const part of req) body += part;
      const data = JSON.parse(body); requests.push(data);
      if (failWrite) { res.statusCode = 503; return res.end(JSON.stringify({ detail: 'PostgreSQL недоступен' })); }
      review = { ...data, id: (review?.id || 0) + 1, created_at: new Date().toISOString() };
      return res.end(JSON.stringify(review));
    }
    if (req.url.startsWith('/api/parameter/')) return res.end(JSON.stringify(parameter()));
    if (req.url.startsWith('/api/tpps/t/kas')) return res.end(JSON.stringify({ kas: [{ id: '5', name: 'К-5' }] }));
    if (req.url.startsWith('/api/tpps')) return res.end(JSON.stringify({ tpps: [{ id: 't', name: 'ТЭЦ' }] }));
    return res.end(JSON.stringify(payload()));
  }
  const file = req.url.split('?')[0].slice(1);
  if (assets[file]) { res.setHeader('Content-Type', file.endsWith('.css') ? 'text/css' : 'text/javascript'); return res.end(assets[file]); }
  res.setHeader('Content-Type', 'text/html');
  res.end('<html><head><link rel="stylesheet" href="/app.css"></head><body><div id="root"></div><script type="module" src="/app.js"></script></body></html>');
});
await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
const chrome = process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const browser = await chromium.launch({ headless: true, ...(existsSync(chrome) ? { executablePath: chrome } : {}) });
try {
  for (const theme of ['dark', 'light']) {
    review = null; canReview = true; failWrite = false;
    const page = await browser.newPage({ viewport: { width: 1440, height: 1050 } });
    const errors = []; page.on('pageerror', error => errors.push(error.message));
    await page.addInitScript(value => localStorage.setItem('dashboard-theme', value), theme);
    await page.goto(`http://127.0.0.1:${server.address().port}/?tpp=t&ka=5&tab=parameters`);
    await page.getByText('Precision: 84%', { exact: true }).waitFor();
    assert.equal(await page.locator('.tab-context').count(),0);
    assert(await page.locator('.unit-tabs button > span').first().evaluate(el=>parseFloat(getComputedStyle(el).fontSize))>=14);
    const unitBox = await page.locator('.boiler-tile.active').boundingBox();
    const qualityBox = await page.locator('.model-accuracy').boundingBox();
    assert(qualityBox.x >= unitBox.x + unitBox.width - 1, 'Quality must sit to the right of the boiler selector');
    await page.getByRole('button', { name: 'Карточки', exact: true }).click();
    await page.locator('.sensor-card').first().click();
    const controls = page.getByRole('region', { name: 'Экспертная проверка' });
    await page.getByText('55,5%',{exact:true}).waitFor();
    await page.getByText('вклад в отклонение котла 55,5%',{exact:true}).waitFor();
    await controls.getByRole('button', { name: 'Опровергнуть тревогу', exact: true }).click();
    await controls.getByLabel('Комментарий эксперта').fill('Проверено: штатная работа');
    failWrite = true;
    await controls.getByRole('button', { name: 'Сохранить решение', exact: true }).click();
    await controls.getByRole('alert').filter({ hasText: 'PostgreSQL недоступен' }).waitFor();
    assert.equal(review, null);
    failWrite = false;
    await controls.getByRole('button', { name: 'Сохранить решение', exact: true }).click();
    await controls.getByText('Тревога опровергнута', { exact: true }).waitFor();
    assert.equal(requests.at(-1).observation_id, 100);
    assert.equal(requests.at(-1).supersedes_id, null);
    await page.screenshot({ path: `../.ruff_cache/expert-${theme}.png` });
    await page.keyboard.press('Escape');
    await page.locator('.sensor-card .badge-reviewed').waitFor();
    await page.locator('.sensor-card').first().click();
    await controls.getByRole('button', { name: 'Подтвердить проблему', exact: true }).click();
    await controls.getByLabel('Тип проблемы').selectOption('equipment_fault');
    await controls.getByLabel('Проверяемое оборудование').selectOption('20');
    await controls.getByRole('button', { name: 'Сохранить решение', exact: true }).click();
    await controls.getByText('Проблема подтверждена', { exact: true }).waitFor();
    assert.equal(requests.at(-1).supersedes_id, 1);
    assert.equal(requests.at(-1).f_id, 20);
    assert.equal(requests.at(-1).observation_id, 200);
    assert.equal(parameter().riskScore, 2.4);
    await page.keyboard.press('Escape');
    assert.equal(await page.locator('.sensor-card .badge-reviewed').count(), 0);
    canReview = false;
    await page.locator('.sensor-card').first().click();
    await controls.getByText('Экспертная проверка временно недоступна', { exact: true }).waitFor();
    assert(await controls.getByRole('button', { name: 'Опровергнуть тревогу', exact: true }).isDisabled());
    assert.deepEqual(errors, []);
    console.log(theme, 'accuracy, failed write, rejection, correction, suppression and permissions: OK');
    await page.close();
  }
} finally { await browser.close(); server.close(); }
