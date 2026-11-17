import {build} from 'esbuild';
import {createRequire} from 'node:module';
const require = createRequire(import.meta.url);
let chromium;
try { ({chromium} = require('playwright')); } catch { ({chromium} = require('../dashboard/predictive_maintenance_dashboard/node_modules/playwright')); }
import http from 'node:http';
import assert from 'node:assert/strict';
const built=await build({stdin:{contents:`import React from 'react';import{createRoot}from'react-dom/client';import App from './App.jsx';createRoot(document.getElementById('root')).render(<App/>);`,resolveDir:process.cwd()+'/src',loader:'jsx'},bundle:true,write:false,outfile:'app.js',format:'esm',define:{'import.meta.env':'{}'}});
const assets=Object.fromEntries(built.outputFiles.map(f=>[f.path.split(/[\\/]/).at(-1),f.text]));
const params=Object.fromEntries(Array.from({length:240},(_,i)=>{const direction=['increasing','decreasing','stable'][i%3];const name='Датчик '+i;return[name,{name,column:name,equipment:[{name:'Мельница А',code:'M-A'}],type:'numeric',category:i%2?'Current':'Temperature',categoryLabel:i%2?'Токи':'Температура',current:i,unit:'А',riskLevel:'G',riskScore:0.2,trendDirection:direction,trend:direction,changePct:i%3,sparkline:[1,2,3],min:0,max:300,model:{evaluated:true},norm:{label:'0–300'}}]}));
const payload={overview:{equipmentName:'К-5',operatingState:'working',operatingStateLabel:'Работа',technicalStatus:'normal',technicalStatusLabel:'Норма',classifier:{status:'ok',risk:false,horizonHours:168},asOf:'2026-11-10T00:00:00',dataRange:{start:'2025-01-01',end:'2026-11-10'}},summary:{healthScore:90,technicalStatusLabel:'Норма',byCategory:[{category:'Current',label:'Токи',total:120,worstRisk:'G'},{category:'Temperature',label:'Температура',total:120,worstRisk:'G'}],byRisk:{G:240},trendCounts:{increasing:80,decreasing:80,stable:80},totalParameters:240,states:[],frozen:[],unavailable:[],missing:[],healthSeries:[]},parameters:params,kpis:[],alerts:[{id:'linked-sensor',kind:'sensor',parameter:'Датчик 0',column:'Датчик 0',active:true,riskLevel:'B',category:'Current',categoryLabel:'Токи',message:'Отклонение',equipment:[{name:'Мельница А',code:'M-A'}],sensors:[],reasons:[],recommendation:'Проверить Мельница А (M-A)'}]};
const server=http.createServer((req,res)=>{if(req.url.startsWith('/api/')){res.setHeader('Content-Type','application/json');res.end(JSON.stringify(req.url.startsWith('/api/parameter/')?{...params[decodeURIComponent(req.url.split('/api/parameter/')[1].split('?')[0])],timeline:[],statistics:{}}:req.url.startsWith('/api/tpps/t/kas')?{kas:[{id:'5',name:'К-5'}]}:req.url.startsWith('/api/tpps')?{tpps:[{id:'t',name:'ТЭЦ'}]}:payload));return;}const name=req.url.split('?')[0].slice(1);if(assets[name]){res.setHeader('Content-Type',name.endsWith('css')?'text/css':'text/javascript');res.end(assets[name]);}else{res.setHeader('Content-Type','text/html');res.end('<html><head><link rel="stylesheet" href="/app.css"></head><body><div id="root"></div><script type="module" src="/app.js"></script></body></html>');}});
await new Promise(r=>server.listen(0,'127.0.0.1',r));
const browser=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true});
try{
for(const theme of ['dark','light']){
 const page=await browser.newPage({viewport:{width:1440,height:950}});const errors=[];page.on('pageerror',e=>errors.push(e.message));
 await page.addInitScript(theme=>localStorage.setItem('dashboard-theme',theme),theme);
 await page.goto(`http://127.0.0.1:${server.address().port}/?tpp=t&ka=5&tab=parameters`);
 await page.locator('.parameters-panel').waitFor();
 await page.getByRole('button',{name:'Карточки',exact:true}).click();
 await page.locator('.sensor-card').first().waitFor();
 const colors=()=>page.evaluate(()=>Object.fromEntries(['html','body','.app-shell','.sensor-card','.search-field input'].map(sel=>{const s=getComputedStyle(document.querySelector(sel));return[sel,[s.backgroundColor,s.backgroundImage,s.color]];})));
 const before=await colors();await page.locator('input[type=search]').fill('Датчик 239');await page.waitForTimeout(100);const after=await colors();console.log(theme,'colors',JSON.stringify({before,after}));assert.deepEqual(before,after);
 await page.locator('input[type=search]').fill('');
 await page.getByRole('button',{name:'Детализация',exact:true}).click();
 await page.locator('.trend-summary-item').first().waitFor();
 for(let i=0;i<3;i++){
  await page.locator('.trend-summary-item').nth(i).click();await page.waitForTimeout(50);
  assert.equal(await page.locator('.sensor-card').count(),80);
  const names=await page.locator('.sensor-card h3').allTextContents(); assert(names.every(name=>Number(name.split(' ').at(-1))%3===i));
  console.log(theme,'trend',i,'cards',await page.locator('.sensor-card').count());
  await page.getByRole('button',{name:'Детализация',exact:true}).click();
 }
 await page.getByRole('button',{name:/^Параметры/}).click();
 await page.locator('.sensor-card').first().click();
 await page.getByRole('heading',{name:'Связанное оборудование',exact:true}).waitFor();
 assert((await page.locator('.modal-block.equipment').textContent()).includes('Мельница А (M-A)'));
 console.log(theme,'equipment mapping visible in parameter modal');
 await page.keyboard.press('Escape');
 await page.getByRole('button',{name:/^Предупреждения/}).click();
 await page.locator('.alert-equipment').first().waitFor();
 assert((await page.locator('.alert-equipment').first().textContent()).includes('Мельница А (M-A)'));
 console.log(theme,'equipment mapping visible in alert');
 assert.deepEqual(errors,[]);await page.close();
}
}finally{await browser.close();server.close();}
