import { createRequire } from "node:module";
import assert from "node:assert/strict";
const require = createRequire(import.meta.url);
let chromium;
try { ({ chromium } = require("playwright")); }
catch { ({ chromium } = require("../dashboard/predictive_maintenance_dashboard/node_modules/playwright")); }
const browser = await chromium.launch({headless:true, executablePath:process.env.CHROME_PATH || "C:/Program Files/Google/Chrome/Application/chrome.exe"});
const context = await browser.newContext({viewport:{width:1200,height:700}, locale:"ru-RU", timezoneId:"Asia/Irkutsk"});
const page = await context.newPage();
const errors = [];
page.on("pageerror", error => errors.push(error.message));
try {
  // In-memory component fixture: no demo API or authentication bypass in sources.
  await page.route("**/__health_chart_test__", route => route.fulfill({contentType:"text/html", body:`
    <html lang="ru"><head><link rel="stylesheet" href="/src/styles.css"></head><body><div id="root"></div>
    <script type="module">
      import React from "/node_modules/.vite/deps/react.js";
      import ReactDOM from "/node_modules/.vite/deps/react-dom_client.js";
      import RefreshRuntime from "/@react-refresh";
      RefreshRuntime.injectIntoGlobalHook(window);
      window.$RefreshReg$=()=>{};
      window.$RefreshSig$=()=>type=>type;
      window.__vite_plugin_react_preamble_installed__=true;
      const {default:HistoryChart}=await import("/src/components/HistoryChart.jsx");
      const root=ReactDOM.createRoot(document.getElementById('root'));
      window.setTestPoints=points=>root.render(React.createElement(HistoryChart,{points}));
      const end=Date.parse('2026-11-10T12:00:00Z');
      window.testPoints=Array.from({length:240},(_,i)=>({time:new Date(end-(239-i)*3600000).toISOString(),value:i===220?null:60+i%40}));
      window.setTestPoints(window.testPoints);
    </script></body></html>`}));
  await page.goto("http://127.0.0.1:5173/__health_chart_test__");
  await page.locator(".history-hit").first().waitFor().catch(error => { throw new Error(`${error.message}\n${errors.join('\n')}`); });
  assert.equal(await page.locator(".history-hit").count(),72);
  const line72=await page.locator(".history-line").getAttribute("d");
  await page.getByRole("button",{name:"24 ч",exact:true}).click();
  assert.equal(await page.locator(".history-hit").count(),24);
  assert.notEqual(await page.locator(".history-line").getAttribute("d"),line72);
  await page.getByRole("button",{name:"7 дней",exact:true}).click();
  assert.equal(await page.locator(".history-hit").count(),168);
  await page.getByRole("button",{name:"72 ч",exact:true}).click();
  assert.equal(await page.locator(".history-hit").count(),72);
  // A ready memoized chart still updates on a new boiler or timestamp.
  await page.evaluate(()=>window.setTestPoints(window.testPoints.slice(-12)));
  await page.locator(".chart-caption").filter({hasText:"12 из 72"}).waitFor();
  assert.equal(await page.locator(".history-hit").count(),12);
  await page.evaluate(()=>window.setTestPoints(window.testPoints.slice(-12).map(p=>({...p,value:null}))));
  await page.locator(".chart-empty").waitFor();
  assert.deepEqual(errors,[]);
  console.log("PASS: KTS periods show exactly 24/72/168 points, curves change, shorter history is explicit and null values stay unassessed");
} finally { await context.close(); await browser.close(); }
