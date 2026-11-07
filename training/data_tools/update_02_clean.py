"""Install compact 02 in place, preserving user settings and making an atomic backup."""
import ast
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import uuid


def cell(kind,source):
    value=dict(cell_type=kind,id=hashlib.sha256((kind+source).encode()).hexdigest()[:12],
               metadata={},source=source.splitlines(keepends=True))
    if kind=='code':value.update(outputs=[],execution_count=None)
    return value


PROFILE='''# Настройки нового обучения 02. SETTINGS, SENSOR_RULES и REPORT выше сохраняются.
PROFILE = {
    "enabled": True,                # False: только новый вывод, прежние правила обучения.
    "use_journal": False,           # True: источник содержит Ж_Состояние и Ж_аномалия.
    "allow_small_samples": True,    # Без минимумов 500/168/48 часов.
    "minimum_history_months": 1,    # Календарный период, не 720 измерений.
    "start": None,                  # None: вся исходная история; или "2025-07-01".
    "stop": None,                   # Не включая указанную дату.
    "anomaly_buffer_hours": 5,
    "drop_empty_initial": True,     # Только полностью пустые в начале каналы, не постоянные.
    "threshold_methods": ["global"],
}
REPORT = {**REPORT, "views": ["mean::instant", "top5::instant"]}
CFG = configure_02(notebook_config(SETTINGS, SENSOR_RULES), PROFILE)
print("Модели:", CFG["models"], "варианты:", CFG["feature_sets"])
print("Начало проверки:", CFG["first_test"], "результаты:", CFG["output"])
'''

BOOT_GUARD='''if not hasattr(LF, "CORRECTION_BASES") or getattr(LF, "THRESHOLD_RUNTIME_CONTRACT", 0) < 3 or getattr(LF, "DETECTOR_NOTEBOOK_CONTRACT", 0) < 1:
    raise RuntimeError("После замены training/lib перезапустите ядро один раз. Сохранённые модели удалять не нужно.")
'''
REPORT_IMPORT='''import detector_notebook_clean as DR
if getattr(DR, "CONTRACT", 0) < 1:
    raise RuntimeError("Обновите training/lib и перезапустите ядро.")
'''
TRAIN='''if ISSUES:
    raise ValueError("Исправьте проблемы источников в SETTINGS и повторите раздел 2.")

TRAINING_RESULT = None
try:
    TRAINING_RESULT = LF.run(CFG, train_classifiers=False, contexts=CONTEXTS, live_options=None)
except KeyboardInterrupt:
    print("Расчёт остановлен. Готовые модели сохранены; результаты доступны в разделе 4.")
else:
    print("Расчёт завершён. Выведите готовые результаты в разделе 4.")
'''


def update(path,library_root=None):
    path=Path(path).resolve();original=path.read_bytes()
    book=json.loads(original.decode('utf-8-sig'))
    if not any('SETTINGS' in ''.join(c.get('source',[])) for c in book['cells']):
        raise ValueError('В ноутбуке не найден SETTINGS; файл не изменён')
    has_profile=any(re.search(r'(?m)^PROFILE\s*=', ''.join(c.get('source',[]))) for c in book['cells'])
    cells=[];found_report=False;found_train=False;found_boot=False
    for old in book['cells']:
        source=''.join(old.get('source',[]));replacement=source
        if old['cell_type']=='markdown':
            if source.startswith('### Сравнение способов порога'):continue
            if source.startswith('## 7. Только просмотр готового классификатора'):continue
            if source.startswith('# 02 ·'):
                replacement='''# 02 · Обучение моделей и оценка тревог

Один выбранный датасет, все выбранные модели. Формат результатов — как в 06:
графики с разметкой, classification report, confusion matrix, ROC/PR и компактная итоговая таблица.
По умолчанию показываются mean::instant и top5::instant с единым порогом.
Классификаторы здесь не обучаются.

После прерывания можно выполнить раздел 4: RESULT и LIVE не требуются. После перезапуска
ядра выполните подготовку, пропустите раздел 3 и откройте раздел 4.
Предыдущий ноутбук автоматически сохранён рядом как *.before_clean_2026-11-07.*.ipynb.
'''
            elif source.startswith('## 1. Настройки'):
                replacement='''## 1. Настройки

SETTINGS, SENSOR_RULES и REPORT сохраняются из вашего прежнего 02. Пути, группы котлов,
выбор моделей, conditions/related/forecast, горизонты и сценарии меняются как раньше.
Прежние значения run_thresholds также сохраняются.

PROFILE ниже включает правила обучения из 06. start=None сохраняет всю доступную историю,
first_test берётся из SETTINGS. История до июля не отрезается автоматически.
use_journal=True включает отбор по Ж_Состояние=Работа и исключение Ж_аномалия с ±5 часами;
при оценке это окно также не считается ложной тревогой. Без журнала оставьте False.

При allow_small_samples=True снимаются прежние минимумы 500/168/48; обучение и калибровка
остаются раздельными. До первого обучения требуется минимум один календарный месяц
с первого пригодного нормального измерения. Последние 14 дней допускаются в норму с прежней
задержкой. Пустой котёл ждёт следующие месяцы, остальные продолжают работу.

Первое обучение использует доступную историю до first_test. Затем добавляются подходящие
часы предыдущих месяцев. Если обновление/калибровка невозможны, используется прежняя модель
с прежними порогами. При отсутствии обязательных текущих датчиков классический AAKR/MSET
не может построить полный вектор — на графике остаётся пропуск.

Новые правила меняют выборки: для нового эксперимента рекомендуется новый SETTINGS['output'].
Чтобы только посмотреть прежний расчёт без изменения подготовки, задайте PROFILE['enabled']=False
и пропустите ячейку обучения.
'''
            elif source.startswith('### Служебный код вывода'):
                replacement='### Вывод результатов\n\nВыполните короткий импорт библиотеки отчётов ниже.\n'
            elif source.startswith('## 2. Данные до обучения'):
                replacement='## 2. Данные до обучения\n\nКраткая сводка, графики нагрузки и разметки, примеры данных и список входов.\n'
            elif source.startswith('## 3. Обучение'):
                replacement='''## 3. Обучение и последовательная проверка

cutoff — дата среза доступной истории. На срезе 1 марта используются только доступные данные
до марта, после чего оценивается март. Каждый котёл/модель сохраняет свои месячные контрольные
точки и экспорт для дашборда. Повторный запуск с теми же параметрами продолжает сохранённый расчёт.
Нулевой объём нормы в начале не останавливает другие модели: первая проверка начнётся позже.

Прогресс обновляется в одном блоке; графики и метрики выводятся в разделе 4, без двойного расчёта отчёта.
После остановки переходите в раздел 4. Последняя модель не используется для ретроспективной
проверки собственной обучающей истории: читаются только сохранённые прогнозы своего месяца.
'''
            elif source.startswith('## 4. Все результаты'):
                replacement='''## 4. Результаты без обучения

У каждой модели используются все её рассчитанные часы, без пересечения с другими моделями.
Графики показывают весь выбранный период и исходную разметку состояний. Предаварийные окна
строятся по оценочному реестру: дата физического останова, а при её отсутствии — начало аварийной
метки с указанием источника даты в сохранённом реестре. Ж_аномалия сама по себе аварией не становится.
support — число часовых примеров, а не число событий. Прогнозов нет — часы не подменяются нулями.
Дополнительные диагностические таблицы не выводятся. Метрики, PNG и отчёты также сохраняются.
'''
            elif source.startswith('## 6. Сохранённые модели'):
                replacement='## 6. Сохранённые модели\n\nВывод путей экспортированных моделей для дашборда, без дополнительной таблицы.\n'
            elif source.startswith('## 5. Проверка конкретных участков'):
                replacement='''## 5. Необязательная проверка отдельного участка

Задайте период/котёл в SEGMENT и переключите SHOW_SEGMENT=True. По умолчанию этот блок
выключен, чтобы «Выполнить всё» не строило полный отчёт повторно. Обучение не запускается.
'''
        else:
            if re.search(r'(?m)^SETTINGS\s*=',source):
                cells.append(old)
                if not has_profile:cells.append(cell('code',PROFILE));has_profile=True
                continue
            if 'CLASSIFIER_VIEW =' in source and 'saved_classifier_report' in source:continue
            if 'import monitoring_v3.pipeline as LF' in source:
                found_boot=True
                replacement=re.sub(r'(?m)^if not hasattr\(LF,[^\n]+:\n    raise RuntimeError\([^\n]*\)\n',lambda m:BOOT_GUARD,replacement,count=1)
                marker='import monitoring_v3.pipeline as LF\n'
                line='from monitoring_v3.notebook_profile import configure as configure_02\n'
                if line not in replacement:replacement=replacement.replace(marker,marker+line)
            if '_DETECTOR_REPORT' in source or 'import detector_notebook_clean as DR' in source:
                replacement=REPORT_IMPORT;found_report=True
            elif 'LF.run(' in source:
                replacement=TRAIN;found_train=True
            elif 'load_sources(CFG' in source:
                replacement=replacement.replace('CFG = notebook_config(SETTINGS, SENSOR_RULES)',
                    'CFG = configure_02(notebook_config(SETTINGS, SENSOR_RULES), PROFILE)')
            elif 'Экспорты моделей для дашборда' in source or 'MODELS = DR.models_report' in source:
                replacement='MODELS = DR.models_report(CFG)\n'
            elif 'SEGMENT_METRICS = DR.render_detector_results(CFG, CONTEXTS, SEGMENT)' in source and 'SHOW_SEGMENT' not in source:
                replacement='SHOW_SEGMENT = False\n'+source.replace(
                    'SEGMENT_METRICS = DR.render_detector_results(CFG, CONTEXTS, SEGMENT)',
                    'if SHOW_SEGMENT:\n    SEGMENT_METRICS = DR.render_detector_results(CFG, CONTEXTS, SEGMENT)\nelse:\n    print("Просмотр участка выключен; основной отчёт находится в разделе 4.")')
        if replacement!=source:
            value={**old,'source':replacement.splitlines(keepends=True)}
            if value['cell_type']=='code':value.update(outputs=[],execution_count=None)
        else:value=old
        cells.append(value)
    if not (found_boot and found_report and found_train and has_profile):
        raise ValueError('Не найдены импорт LF, отчёт и обучение 02; файл не изменён')
    for i,c in enumerate(cells):
        if c['cell_type']=='code':compile(''.join(c['source']),f'02 cell {i}','exec')
    book['cells']=cells
    updated=(json.dumps(book,ensure_ascii=False,indent=1)+'\n').encode('utf-8')
    if updated==original:return None
    backup=path.with_name(path.stem+'.before_clean_2026-11-07.'+uuid.uuid4().hex[:8]+path.suffix)
    shutil.copy2(path,backup)
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        temporary.write_bytes(updated)
        if path.read_bytes()!=original:raise RuntimeError('Ноутбук изменился во время обновления')
        temporary.replace(path)
    finally:
        if temporary.exists():temporary.unlink()
    return backup


if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    target=Path(sys.argv[1]) if len(sys.argv)>1 else root/'02_Обучение.ipynb'
    backup=update(target)
    print('02 обновлён; SETTINGS, SENSOR_RULES, REPORT и пути сохранены: '+str(target))
    if backup:print('Копия прежнего 02: '+str(backup))
