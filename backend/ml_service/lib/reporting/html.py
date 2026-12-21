"""Bounded inline tables and embedded figures for notebook reports."""

import base64
from html import escape
from io import BytesIO
from pathlib import Path

import pandas as pd


def read_csv(path):
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def details(title, body, opened=False):
    return (
        "<details"
        + (" open" if opened else "")
        + "><summary><b>"
        + escape(str(title))
        + "</b></summary>"
        + body
        + "</details>"
    )


def table(title, frame, opened=False):
    body = (
        "<p>Нет записей.</p>"
        if frame.empty
        else '<div style="overflow:auto;max-height:520px">'
        + frame.to_html(index=False, escape=True, na_rep="—", max_rows=None, max_cols=None)
        + "</div>"
    )
    return details(title, body, opened)


def figure_html(fig, path):
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = BytesIO()
    try:
        fig.savefig(buffer, format="png", dpi=110, bbox_inches="tight")
        payload = buffer.getvalue()
        path.write_bytes(payload)
        return (
            '<img style="max-width:100%;height:auto" src="data:image/png;base64,'
            + base64.b64encode(payload).decode()
            + '">'
        )
    finally:
        plt.close(fig)


def show_html(body):
    from IPython.display import HTML, display

    display(HTML(body))
