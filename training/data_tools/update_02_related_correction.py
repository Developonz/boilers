"""Refresh embedded report/bootstrap without replacing user notebook settings."""
import ast
import json
import re
from pathlib import Path
import shutil
import sys
import uuid


def update(path,library_root=None):
    path=Path(path).resolve()
    if 'import detector_notebook_clean as DR' in path.read_text(encoding='utf-8-sig'):
        from update_02_clean import update as update_clean
        return update_clean(path,library_root)
    library_root=Path(library_root or path.parent/'lib')
    source=(library_root/'detector_notebook.py').read_text(encoding='utf-8')
    original=path.read_bytes()
    book=json.loads(original.decode('utf-8-sig'))
    report_found=False;bootstrap_found=False
    guard='if not hasattr(LF, "CORRECTION_BASES") or len(LF.CORRECTION_BASES) != 3 or getattr(LF, "THRESHOLD_RUNTIME_CONTRACT", 0) < 3:\n    raise RuntimeError("В памяти Jupyter старая версия библиотек. После замены lib перезапустите ядро один раз. Сохранённые модели удалять не нужно.")\n'
    for cell in book['cells']:
        if cell['cell_type']!='code':continue
        code=''.join(cell['source']);before=code
        if '_DETECTOR_REPORT' in code:
            for node in ast.walk(ast.parse(code)):
                if (isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='exec'
                    and node.args and isinstance(node.args[0],ast.Constant) and isinstance(node.args[0].value,str)
                    and 'def preparation_report' in node.args[0].value):
                    code=code.replace(ast.get_source_segment(code,node.args[0]),repr(source),1)
                    report_found=True;break
        marker='import monitoring_v3.pipeline as LF\n'
        if marker in code:
            bootstrap_found=True
            code,count=re.subn(r'(?m)^if not hasattr\(LF, "(?:RelatedCorrectionModel|CORRECTION_BASES)"\)[^\n]*:\n    raise RuntimeError\([^\n]*\)\n',lambda m:guard,code,count=1)
            if not count:
                code=code.replace(marker,marker+guard,1)
        if 'LF.run(' in code:
            # Edit only training calls, preserving every existing argument and setting.
            calls=[n for n in ast.walk(ast.parse(code)) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
                and isinstance(n.func.value,ast.Name) and n.func.value.id=='LF' and n.func.attr=='run'
                and (not any(k.arg=='contexts' for k in n.keywords) or not any(k.arg=='live_options' for k in n.keywords))]
            for node in sorted(calls,key=lambda n:(n.lineno,n.col_offset),reverse=True):
                old=ast.get_source_segment(code,node)
                prefix=old[:-1].rstrip()
                extras=[]
                if not any(k.arg=='contexts' for k in node.keywords):extras.append('contexts=CONTEXTS')
                if not any(k.arg=='live_options' for k in node.keywords):extras.append('live_options={"show_risk": False, "start": REPORT.get("start"), "end": REPORT.get("end")}')
                code=code.replace(old,prefix+(' ' if prefix.endswith(',') else ', ')+', '.join(extras)+')',1)
        if code!=before:
            cell['source']=code.splitlines(keepends=True)
            cell['outputs']=[];cell['execution_count']=None
    if not report_found or not bootstrap_found:
        raise ValueError('Не найден встроенный отчёт/импорт LF в этом варианте 02. Файл не изменён.')
    info='''### Сравнение способов порога

По умолчанию сравниваются global, regime, quantile и conformal. Для каждого выбранного вида отклонения
выводятся отдельные графики сглаженного отклонения и действующего почасового порога, а также метрики.
В обновляемом блоке показываются все способы для mean::instant и основного бюджета; настройки
передаются аргументом live_options в LF.run, отдельная переменная LIVE не нужна. В итоговом отчёте способы
разворачиваются внутри выбранных REPORT.views. Чтобы показать подробные отчёты по всем бюджетам,
задайте REPORT["budgets"] = CFG["alarm_budgets"]. Общая таблица уже включает все бюджеты.

Параметры задаются в SETTINGS["threshold_policy"]. По умолчанию methods=["global", "regime", "quantile", "conformal"],
quantile=0.99, inputs=[] (используются нагрузка и доступный топливный режим). Проверяемые датчики,
текущие отклонения и их лаги входами пороговой модели не являются.
История разделяется по времени на fit / conformal / budget; тест не участвует в подборе.
Недостаток истории и незнакомые режимы явно помечаются как fallback на единый порог.
При обновлении способов порога сохранённые регрессоры восстанавливаются, перекалибровываются пороги
и пересчитываются месячные оценки. Данные и параметры основного регрессора должны совпадать.
'''
    existing=next((c for c in book['cells'] if c.get('id')=='adaptive-thresholds-info'),None)
    if existing is not None:existing['source']=info.splitlines(keepends=True)
    else:
        position=next((i+1 for i,c in enumerate(book['cells']) if c['cell_type']=='markdown' and '## 3.' in ''.join(c['source'])),len(book['cells']))
        book['cells'].insert(position,dict(cell_type='markdown',id='adaptive-thresholds-info',metadata={},source=info.splitlines(keepends=True)))
    for cell in book['cells']:
        if cell['cell_type']=='code':compile(''.join(cell['source']),str(path),'exec')
    updated=(json.dumps(book,ensure_ascii=False,indent=1)+'\n').encode('utf-8')
    if updated==original:return None
    backup=path.with_name(path.stem+'.before_related_correction.'+uuid.uuid4().hex[:8]+path.suffix)
    shutil.copy2(path,backup)
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        temporary.write_bytes(updated)
        if path.read_bytes()!=original:raise RuntimeError('Ноутбук изменился во время обновления. Повторите запуск.')
        temporary.replace(path)
    finally:
        if temporary.exists():temporary.unlink()
    return backup


if __name__=='__main__':
    training=Path(__file__).resolve().parents[1]
    target=Path(sys.argv[1]) if len(sys.argv)>1 else training/'02_Обучение.ipynb'
    backup=update(target,training/'lib')
    print('02 обновлён; SETTINGS, SENSOR_RULES и пути сохранены: '+str(target))
    if backup:print('Копия прежнего ноутбука: '+str(backup))
