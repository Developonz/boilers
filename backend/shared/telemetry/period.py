"""The shared navigation and historical-calculation boundary."""

import os
from datetime import date

import pandas as pd


def dashboard_start():
    value = os.getenv("DASHBOARD_START_DATE", "").strip()
    if not value:
        return None
    try:
        day = date.fromisoformat(value)
        if value != day.isoformat():
            raise ValueError(value)
        return pd.Timestamp(day)
    except ValueError as error:
        raise ValueError("DASHBOARD_START_DATE должен быть датой ГГГГ-ММ-ДД") from error


def first_selectable_hour(start, end):
    configured = dashboard_start()
    if configured is None:
        return start
    lower = max(start, configured)
    if lower > end:
        raise ValueError("В источнике нет часов начиная с DASHBOARD_START_DATE")
    return lower
