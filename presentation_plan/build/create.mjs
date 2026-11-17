import fs from 'node:fs/promises';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
const req=createRequire('C:/Users/zapru/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/runtime.cjs');
const {Presentation,PresentationFile}=await import(pathToFileURL(req.resolve('@oai/artifact-tool')).href);
const root=process.cwd();
const skill='C:/Users/zapru/.codex/plugins/cache/openai-primary-runtime/presentations/26.1111.10930/skills/presentations';
const p=Presentation.create({slideSize:{width:1280,height:720}});
const bg='#F4F2EC',ink='#18353D',accent='#C26336',muted='#667579';
function text(s,str,x,y,w,h,size=28,color=ink,bold=false){const a=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});a.text=str;a.text.style={fontFamily:'Arial',fontSize:size,color,bold};}
const items=[
['Зачем энергетике прогноз отказов',['Последствия отказа для станции и потребителей','Надёжность оборудования и непрерывность теплоснабжения','Задача раннего обнаружения неисправности'],'Фото оборудования ТЭЦ или котельной'],
['Подходы к обслуживанию',['Ремонт после отказа','Плановое обслуживание по графику','Обслуживание по фактическому состоянию'],'Сравнение подходов на одном агрегате'],
['Что такое предиктивная аналитика',['Простое определение и задачи прогноза','Различие контроля, диагностики и прогнозирования','Пример предупреждения для эксплуатационного персонала'],'Короткий пример на насосном агрегате'],
['Данные теплоэнергетического объекта',['Параметры котла и пароводяного тракта','Показатели насосов и тягодутьевых машин','Нагрузка, режимы работы и история ремонтов'],'Схема оборудования с точками измерений'],
['Режим работы и признаки отклонения',['Влияние нагрузки на контролируемые параметры','Ограничения постоянных порогов','Совместный анализ параметров и их динамики'],'Один параметр при разных нагрузках'],
['Котёл: загрязнение поверхностей нагрева',['Физический механизм ухудшения теплообмена','Параметры для наблюдения за состоянием','Проверка отклонения и планирование очистки'],'Схема теплообмена и будущий график параметра'],
['Насос: ухудшение состояния агрегата',['Вибрация и температура подшипников','Связь расхода, напора и потребляемой мощности','Уточнение причины по результатам диагностики'],'Фото насоса с обозначением измерений'],
['Как выявляют отклонение',['Ожидаемые параметры исправного оборудования','Сопоставление прогноза с измерениями','Устойчивость отклонения и оценка неопределённости'],'График ожидаемого и фактического значения'],
['Действия после предупреждения',['Проверка датчиков и текущего режима','Дополнительная диагностика оборудования','Решение об обслуживании и контроль результата'],'Последовательность действий инженера'],
['Эффект и ограничения',['Надёжность, планирование ремонтов и экономичность','Качество данных и ложные предупреждения','Роль эксплуатационного персонала'],'Пример полезного предупреждения и его проверки'],
['Итоги доклада',['Связь физических процессов с измеряемыми данными','Место прогноза в эксплуатации оборудования','Основной вывод и вопросы аудитории'],'Ключевой пример с котлом из основной части']];
const cover=p.slides.add();cover.background.fill=ink;
text(cover,'Предиктивная аналитика\nв теплоэнергетике',72,155,1120,190,60,'#FFFFFF',true);
text(cover,'Как заранее заметить ухудшение\nсостояния оборудования',76,375,1050,110,34,'#E6E4DC');
text(cover,'План доклада на 10–15 минут',76,615,1000,40,22,'#D8AE88');
items.forEach(([title,points,visual],i)=>{const s=p.slides.add();s.background.fill=bg;text(s,String(i+2).padStart(2,'0'),72,48,100,50,24,accent,true);text(s,title,72,119,1115,132,44,ink,true);points.forEach((v,j)=>{text(s,String(j+1).padStart(2,'0'),75,282+j*81,64,45,24,accent);text(s,v,151,278+j*81,1040,65,29,ink);});text(s,'Иллюстрация: '+visual,76,606,1110,70,21,muted);});
await (await PresentationFile.exportPptx(p)).save(root+'/build/draft.pptx');
for(let i=0;i<p.slides.items.length;i++){const b=await p.export({slide:p.slides.items[i],format:'png',scale:1});await fs.writeFile(root+'/build/slide-'+String(i+1).padStart(2,'0')+'.png',new Uint8Array(await b.arrayBuffer()));}
const {finalizePresentation}=await import(pathToFileURL(skill+'/container_tools/artifact_tool_utils.mjs').href);
console.log(await finalizePresentation({workspaceDir:root,candidatePath:root+'/build/draft.pptx',finalPath:root+'/output/predictive_energy_plan.pptx',pythonExecutable:'C:/Users/zapru/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe',integrityValidatorPath:skill+'/container_tools/inspect_presentation_package_integrity.py',layoutValidatorPath:skill+'/container_tools/inspect_presentation_layout_geometry.py',layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--validate-heading-fit'],fontPolicy:{basis:'design',families:['Arial']},verifyArtifactToolImport:true,receiptPath:root+'/build/validation.json'}));
