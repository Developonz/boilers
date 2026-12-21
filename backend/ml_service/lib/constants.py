"""Stable dataset and equipment-state labels."""

TIME_COL, STATE_COL = ("TimeValue", "Состояние")
ST_WORK, ST_FAIL, ST_PLAN, ST_RES, ST_NODATA = (
    "Работа",
    "Аварийный ремонт",
    "Плановый ремонт",
    "Резерв",
    "Нет данных",
)
EV_FAIL, EV_PLAN, EV_RES = ("Авария", "План", "Резерв")
M_STOP, M_START, M_RUN, M_PRESTOP = ("Останов", "Пуск", "Работа", "Перед остановом")
