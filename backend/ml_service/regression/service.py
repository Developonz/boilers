"""Hourly regressor service with per-boiler model and inference caches."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from pathlib import Path
from stat import S_ISREG
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ml_service.regression.kos import Kos, method, use_kos, aakr_health

from shared.profiling import numerical_budget
from shared.model_packages.runtime import package_files
from shared.telemetry.access import file_version, telemetry_moment
from shared.telemetry.fingerprints import FrameFingerprints, frame_identity
from shared.telemetry.period import first_selectable_hour
from shared.telemetry.postgres_source import PostgresTelemetry
from shared.telemetry.steam_load import add_model_load

from .acceleration import cache_counters
from .artifacts import (
    deployed_regressor, find_model_dir, load_model, model_available, regressor_candidates,
    regressor_history_root,
)
from .scoring_policy import mask_spikes_enabled
from .telemetry import read_hourly, resolve_hourly_path
from .types import (
    CLEAN_LOOKBACK_D,
    COND_PREFIX,
    FROZEN_MIN_CHANGE_RATE,
    FROZEN_MIN_H,
    M_PRESTOP,
    M_RUN,
    M_STOP,
    SPIKE_K,
    TIME_COL,
    DataUnavailable,
    Evaluation,
    HistoricalModelUnavailable,
    LoadedModel,
    SensorEval,
    _finite,
    no_estimate_reason,
)


class RegressorService:
    """Данные + модель + расчёт на момент; результаты кэшируются по моменту."""

    def __init__(
        self,
        base_dir: Path,
        hourly_path: str,
        model_dir: str,
        view: str,
        history_days: Optional[int],
        window_hours: int,
        health_good: float,
        health_zero: float,
        levels: Tuple[float, float, float],
        months_dir: str = "",
        cache_size: int = 8,
        model_unit: str = "",
    ):
        self.base_dir = base_dir
        self.hourly_cfg = hourly_path
        model_root = Path(model_dir)
        self.model_root = model_root if model_root.is_absolute() else base_dir / model_root
        self.months_cfg = months_dir
        self.view_name = view
        self.model_unit = model_unit
        self.history_h = None if history_days is None else max(int(history_days) * 24, int(window_hours) + 96)
        self.window_h = max(1, int(window_hours))
        self.health_good, self.health_zero = float(health_good), float(health_zero)
        self.levels = tuple(float(x) for x in levels)
        # A full-history result includes large per-sensor tables. Retain only
        # the latest such result per boiler, rather than eight full copies.
        self.cache_size = min(cache_size, 1) if self.history_h is None else cache_size
        self._lock = threading.RLock()
        self._data: Optional[Tuple[pd.DataFrame, List[str], List[str]]] = None
        self._data_key: Optional[tuple] = None
        self._paused_read = None
        self._data_identity = object()
        self._fingerprints = FrameFingerprints(max_entries=1)
        self._model: Optional[LoadedModel] = None
        self._months: Optional[Dict[pd.Period, Path]] = None
        self._months_root: Optional[Path] = None
        self._month_models: "OrderedDict[Path, LoadedModel]" = OrderedDict()
        self._stats: Optional[Dict[str, Any]] = None
        self._cache: "OrderedDict[pd.Timestamp, Evaluation]" = OrderedDict()
        self.last_performance: Dict[str, Any] = {}
        self._artifact_stamp = None

    # ---------------------------------------------------------------- данные и модель
    @property
    def hourly_path(self) -> Path:
        return getattr(self, "telemetry_source", None) or resolve_hourly_path(self.base_dir, self.hourly_cfg)

    def data(self) -> Tuple[pd.DataFrame, List[str], List[str]]:
        path = self.hourly_path
        if not path.exists():
            raise DataUnavailable(
                f"Не найден файл часовых данных {path}. Положите hourly.parquet (от opc_to_wide.py) в папку data "
                "или задайте HOURLY_PATH в backend/.env"
            )
        key = file_version(path)
        with self._lock:
            if self._data is None or self._data_key != key:
                try:
                    self._data = self._read_data(path)
                    if self._data[0].empty:
                        raise DataUnavailable(f"В {path} нет часовых данных.")
                except DataUnavailable:
                    raise
                except Exception as exc:
                    raise DataUnavailable(f"Не удалось прочитать {path}: {exc}") from exc
                self._data_key = key
                self._data_identity = object()
                self._fingerprints.items.clear()
                self._stats = None
                self._cache.clear()
            return self._data

    def _read_data(self, path, **bounds):
        lm = self._model
        columns = ((set(lm.scaler_num) | {lm.run_col} | set(lm.mills)) - lm.state_columns) if lm else None
        frame, numeric, text = read_hourly(path, numeric_columns=columns, **bounds)
        if lm is not None and lm.cfg.get("load_definition"):
            frame = add_model_load(frame, lm)
            numeric = list(dict.fromkeys([*numeric, lm.run_col]))
            text = [c for c in text if c != lm.run_col]
        return frame, numeric, text

    def history_window(self, start, end, version):
        """Read one bounded block without pinning the unbounded telemetry cache."""
        path = self.hourly_path
        postgres = isinstance(path, PostgresTelemetry)
        if postgres:
            first, last = path.bounds()
        else:
            _, limits = telemetry_moment(path)
            first, last = pd.Timestamp(limits["start"]), pd.Timestamp(limits["end"])
        start = first if start is None else max(pd.Timestamp(start), first)
        end = min(pd.Timestamp(end), last)
        if self._data is not None and self._data_key == version:
            frame, numeric, text = self._data
            return frame.loc[start:end], numeric, text
        frame, numeric, text = self._read_data(path, start=start, end=end, source_version=version)
        index = pd.date_range(start, end, freq="h", name=TIME_COL).as_unit("ns")
        frame = frame.reindex(index)
        for c in text:
            frame[c] = frame[c].astype(object).where(frame[c].notna(), None)
        if not postgres and file_version(path) != version:
            raise DataUnavailable("Телеметрия обновилась во время чтения. Повторите запрос.")
        return frame, numeric, text

    def release_inference_memory(self):
        """Drop idle in-process state. Current calculations retain their local references."""
        if not self._lock.acquire(blocking=False):
            return False
        try:
            self._cache.clear()
            self._fingerprints.items.clear()
            self._month_models.clear()
            self._model = self._data = self._paused_read = self._stats = None
            self._data_key = None
            return True
        finally:
            self._lock.release()

    def paused_data(self, at):
        path = self.hourly_path
        if not isinstance(path, PostgresTelemetry):
            data = self.data()
            return self._clamp(at, data[0]), data
        with self._lock:
            moment, _ = telemetry_moment(path, at)
            version = file_version(path)
            if self._data_key == version and self._data is not None:
                return moment, self._data
            day = moment.normalize()
            key = (version, day, id(self._model), self.window_h)
            if self._paused_read is None or self._paused_read[0] != key:
                start = day - pd.Timedelta(hours=max(168, self.window_h) - 1)
                end = day + pd.Timedelta(hours=23)
                self._paused_read = (key, self.history_window(start, end, version))
            return moment, self._paused_read[1]

    def model(self) -> LoadedModel:
        """Итоговая модель (обучена до trained_until) — для моментов после этой даты, как в эксплуатации."""
        with self._lock:
            stamp = self._model_stamp()
            if self._artifact_stamp is not None and self._artifact_stamp != stamp:
                self._model = None
            if self._model is None:
                self._model = load_model(regressor_candidates(self.model_root)[0][1],
                                         self.view_name, self.model_unit)
                # data_range() can read telemetry before the model is needed.
                # Re-read it once with the loaded model's numeric schema.
                self._data_key = None
                self._paused_read = None
                self._months = None
                self._month_models.clear()
                self._stats = None
                self._cache.clear()
                self._artifact_stamp = self._model_stamp()
            return self._model

    def _model_stamp(self, *, include_scheduled=True):
        try:
            original = find_model_dir(self.model_root)
        except DataUnavailable:
            original = self.model_root
        root = regressor_history_root(self.model_root, self.months_cfg, self.base_dir)
        folders = {original}
        if include_scheduled:
            from shared.model_packages.scheduled import scheduled_versions

            folders.update(path for _, path in scheduled_versions(self.model_root, "regressor"))
        # Walk the history once. Shared archives are physical dependencies,
        # their virtual Python members are not individual files on disk.
        if root.is_dir():
            folders.update(path for path in root.iterdir() if path.is_dir() and not path.name.startswith("."))
        files = set()
        for folder in folders:
            if not folder.is_dir():
                continue
            for path in folder.iterdir():
                if path.name == "runtime_ref.json":
                    files.update(package_files(folder))
                elif path.name in ("config.json", "manifest.json", "model.py") or path.suffix in (
                    ".joblib", ".cbm", ".pkl", ".npz"
                ):
                    files.add(path)
        stamp = []
        for path in sorted(files):
            try:
                info = path.stat()
            except (FileNotFoundError, NotADirectoryError):
                continue
            if S_ISREG(info.st_mode):
                stamp.append((str(path), info.st_mtime_ns, info.st_size))
        return tuple(stamp)

    def months(self) -> Dict[pd.Period, Path]:
        """Модели месяцев (как онлайн-оценка в ноутбуке 02: модель месяца обучена только на данных до его начала):
        папки ГГГГ-ММ в MODEL_MONTHS_DIR или в «<папка модели>_history» рядом с итоговой моделью."""
        with self._lock:
            if self._months is None:
                root = regressor_history_root(self.model_root, self.months_cfg, self.base_dir)
                found: Dict[pd.Period, Path] = {}
                if root.is_dir():
                    for p in sorted(root.iterdir()):
                        if (p / "config.json").exists() and (p / "model.py").exists():
                            try:
                                found[pd.Period(p.name, freq="M")] = p
                            except ValueError:
                                continue
                self._months, self._months_root = found, root
            return self._months

    def model_for(self, at: pd.Timestamp, final: Optional[LoadedModel] = None) -> LoadedModel:
        """Модель, которой оценивается момент: итоговая — после её даты обучения; раньше — модель месяца момента.
        Итоговая модель «помнит» часы, на которых училась, и в прошлом показывала бы их как норму."""
        lm = final if final is not None else self.model()
        path = deployed_regressor(regressor_candidates(self.model_root), at)
        if path == lm.folder:
            return lm
        historical = path is None
        if historical:
            path = self.months().get(at.to_period("M"))
        if path is None:
            raise HistoricalModelUnavailable(
                f"Нет исторической модели для {at:%Y-%m}. "
                "Оценка итоговой моделью на её обучающей истории недопустима."
            )
        from shared.telemetry.access import read_json

        if historical and not model_available(read_json(path / "config.json"), at):
            raise HistoricalModelUnavailable(f"Историческая модель ещё недоступна на {at:%Y-%m-%d %H:%M}.")
        with self._lock:
            if path in self._month_models:
                self._month_models.move_to_end(path)
            else:
                self._month_models[path] = load_model(path, self.view_name, self.model_unit)
                limit = 1 if isinstance(self.hourly_path, PostgresTelemetry) else 3
                while len(self._month_models) > limit:
                    self._month_models.popitem(last=False)
            return self._month_models[path]

    def data_range(self) -> Dict[str, Optional[str]]:
        if isinstance(self.hourly_path, PostgresTelemetry):
            try:
                return telemetry_moment(self.hourly_path)[1]
            except ValueError as error:
                raise DataUnavailable(str(error)) from error
        df, _, _ = self.data()
        start, end = df.index[0], df.index[-1]
        try:
            min_at = first_selectable_hour(start, end)
        except ValueError as error:
            raise DataUnavailable(str(error)) from error
        return {"start": start.isoformat(), "end": end.isoformat(), "minAsOf": min_at.isoformat()}

    def clamp(self, at: Optional[pd.Timestamp]) -> pd.Timestamp:
        df, _, _ = self.data()
        return self._clamp(at, df)

    @staticmethod
    def _clamp(at, df):
        end = df.index[-1]
        try:
            low = first_selectable_hour(df.index[0], end)
        except ValueError as error:
            raise DataUnavailable(str(error)) from error
        return end if at is None else max(low, min(pd.Timestamp(at).floor("h"), end))

    def input_fingerprint(self, evaluation):
        """Reuse row hashes for overlapping model windows, retaining their original identity."""
        with self._lock:
            if evaluation.history_source_key is self._data_identity and self._data_key is not None:
                return self._fingerprints.identity(
                    self._data[0], evaluation.at, self._data_key, start=evaluation.history_start
                )
        return frame_identity(evaluation.hist, evaluation.at)

    def _sensor_stats(self) -> Dict[str, Any]:
        """Свойства датчиков по всему файлу (как в ноутбуке): доля часов с изменением и обычное часовое изменение."""
        if self._stats is not None:
            return self._stats
        lm = self.model()
        df, numeric, _ = self.data()
        if lm.run_col not in df.columns:
            raise DataUnavailable(f"В данных нет датчика работы котла «{lm.run_col}»")
        numeric = [c for c in numeric if c in lm.inputs]
        mode = self._mode(df)
        run = mode.ne(M_STOP).to_numpy()
        A = np.where(run[:, None], df[numeric].to_numpy(float), np.nan)
        prev = np.vstack([np.full((1, A.shape[1]), np.nan), A[:-1]])
        pairs = ~np.isnan(A) & ~np.isnan(prev)
        n_pairs = pairs.sum(axis=0)
        changed = ((A != prev) & pairs).sum(axis=0)
        rate = np.where(n_pairs > 48, changed / np.maximum(n_pairs, 1), np.nan)
        d1 = pd.DataFrame(A - prev, columns=numeric)
        scale = 1.4826 * (d1 - d1.median()).abs().median()
        skip = {
            lm.run_col,
            *lm.mills,
            *lm.conditions,
        }  # условия модель получает как есть (так же при обучении)
        cleaned = [
            c for c in lm.scaler_num if c in set(numeric) and not c.startswith(COND_PREFIX) and c not in skip
        ]
        self._stats = {"rate": pd.Series(rate, index=numeric), "scale": scale, "cleaned": cleaned}
        return self._stats

    def _mode(self, df: pd.DataFrame) -> pd.Series:
        lm = self.model()
        cfg = lm.cfg
        return lm.module.detect_mode(
            df[cfg["run_col"]].astype(float),
            cfg["run_thr"],
            cfg["startup_steps"],
            cfg["prestop_steps"],
            cfg["min_stop_steps"],
            cfg["ffill_steps"],
        )

    # ---------------------------------------------------------------- расчёт
    def evaluate(self, at: Optional[pd.Timestamp] = None) -> Evaluation:
        start = time.perf_counter()
        with self._lock:
            lm = self.model()
            numerical_budget()
            df, numeric, text = self.data()
            data_identity = self._data_identity
            at = self._clamp(at, df)
            if at in self._cache:
                self._cache.move_to_end(at)
                self.last_performance = {
                    **self.last_performance,
                    "evaluation_cached": True,
                    "total_seconds": time.perf_counter() - start,
                }
                return self._cache[at]
            ev = self._evaluate(df, numeric, text, lm, at)
            ev.history_source_key = data_identity
            self.last_performance["total_seconds"] = time.perf_counter() - start
            self._cache[at] = ev
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
            return ev

    def _clean(self, sl: pd.DataFrame, numeric: List[str]) -> Tuple[pd.DataFrame, Dict[str, int]]:
        """Залипания -> пропуски; скачки сохраняются, если MODEL_MASK_SPIKES=false.
        Возвращает очищенную копию и залипшие на последний час датчики (все числовые) с длиной залипания."""
        st = self._sensor_stats()
        run = self._mode(sl).ne(M_STOP).to_numpy()
        A = np.where(run[:, None], sl[numeric].to_numpy(float), np.nan)
        rate = st["rate"].reindex(numeric).to_numpy(float)
        frozen = np.zeros(A.shape, bool)
        frozen_now: Dict[str, int] = {}
        for j, c in enumerate(numeric):
            if not (rate[j] >= FROZEN_MIN_CHANGE_RATE):
                continue
            a = A[:, j]
            new = np.ones(len(a), bool)
            new[1:] = ~(a[1:] == a[:-1])
            rid = np.cumsum(new) - 1
            length = np.bincount(rid)[rid]
            frozen[:, j] = ~np.isnan(a) & (length >= FROZEN_MIN_H)
            if len(a) and frozen[-1, j]:
                frozen_now[c] = int(length[-1])
        clean = sl.copy()
        cols = st["cleaned"]
        if cols:
            pos = [numeric.index(c) for c in cols]
            B = A[:, pos]
            d1 = np.full_like(B, np.nan)
            d1[1:] = B[1:] - B[:-1]
            d2 = np.full_like(B, np.nan)
            d2[:-1] = B[1:] - B[:-1]
            sc = SPIKE_K * st["scale"].reindex(cols).to_numpy(float)
            with np.errstate(invalid="ignore"):
                spikes = (np.abs(d1) > sc) & (np.abs(d2) > sc) & (np.sign(d1) != np.sign(d2))
            mask = frozen[:, pos] | (spikes if mask_spikes_enabled() else False)
            values = sl[cols].to_numpy(float)
            values[mask] = np.nan
            clean[cols] = values
        return clean, frozen_now

    def _evaluate(
        self, df: pd.DataFrame, numeric: List[str], text: List[str], final: LoadedModel, at: pd.Timestamp
    ) -> Evaluation:
        # показываются только датчики, которые модель получает на вход; оценивает момент модель его месяца
        lm = self.model_for(at, final)
        states = final.state_columns | lm.state_columns
        numeric = [c for c in numeric if c in final.inputs and c not in states]
        text = [c for c in df if c in states]
        cfg, view = lm.cfg, lm.view
        vname = view["name"]
        h0 = df.index[0] if self.history_h is None else at - pd.Timedelta(hours=self.history_h - 1)
        sl = df.loc[h0 - pd.Timedelta(days=CLEAN_LOOKBACK_D) : at]
        if cfg.get("version") == "02-v4" or cfg.get("causal_cleaning"):
            clean, frozen_now = sl.copy(), {}
        else:
            clean, frozen_now = self._clean(sl, numeric)
        hist = df.loc[h0:at]
        model_in = clean.loc[h0:at]
        counters = cache_counters(lm.model)
        score_start = time.perf_counter()
        try:
            r = lm.model.score(model_in)
        except Exception as exc:  # noqa: BLE001 — сообщение модели показываем как есть
            raise DataUnavailable(f"Не удалось посчитать момент {at:%d.%m.%Y %H:%M}: {exc}") from exc
        after = cache_counters(lm.model)
        self.last_performance = dict(
            evaluation_cached=False,
            model_folder=str(lm.folder),
            history_rows=len(model_in),
            score_seconds=time.perf_counter() - score_start,
            **{key: after[key] - counters[key] for key in after},
        )

        hourly = r.hourly
        if vname not in hourly.columns.get_level_values(0):
            raise DataUnavailable(f"В расчёте нет вида «{vname}» (MODEL_VIEW)")
        mode = r.mode.reindex(hist.index)
        ratio = hourly[(vname, "отношение")].astype(float).reindex(hist.index)
        alarm = hourly[(vname, "тревога")].reindex(hist.index).fillna(False).astype(bool)
        scored_mode = mode.isin([M_RUN, M_PRESTOP])
        kos = Kos(hist, self.hourly_path) if use_kos(self) else None
        health = (kos.scores if kos else aakr_health(ratio,self)).where(scored_mode)

        mode_now = str(mode.iloc[-1])
        ratio_now = _finite(ratio.iloc[-1]) if mode_now in (M_RUN, M_PRESTOP) else None
        alarm_now = bool(alarm.iloc[-1]) and ratio_now is not None
        health_now = int(health.iloc[-1]) if pd.notna(health.iloc[-1]) else None

        # ---- ошибки датчиков: только валидные значения (есть факт и ожидание), сглаживание как у модели
        M = r.sensor_errors.get(vname)
        exp = r.expected
        shares = r.contrib_share.get(vname)
        checked = [c for c in lm.checked if M is not None and c in M.columns]
        errors = errors_smooth = None
        if M is not None and checked:
            if exp is not None:
                fact_e = exp.xs("факт", axis=1, level=1).reindex(index=M.index, columns=checked)
                exp_e = exp.xs("ожидание", axis=1, level=1).reindex(index=M.index, columns=checked)
                spr_e = exp.xs("разброс", axis=1, level=1).reindex(index=M.index, columns=checked)
                valid = fact_e.notna() & exp_e.notna() & spr_e.notna()
            else:
                valid = model_in.reindex(index=M.index, columns=checked).notna()
            errors = M[checked].astype(float).where(valid)
            errors_smooth = errors.rolling(f"{int(cfg.get('smooth_steps', 6))}h", min_periods=1).mean()

        scored_now = errors is not None and at in errors.index
        if ratio_now is None:
            hour = hourly[vname].loc[at] if at in hourly.index else {}
            not_scored = no_estimate_reason(mode_now, lm, hist.loc[at], hour, r.missing)
        elif not scored_now:
            not_scored = "нет поканальных отклонений за этот час"
        else:
            not_scored = ""

        # ---- эпизоды тревог выбранного вида
        episodes: List[Dict[str, Any]] = []
        al = r.alarms
        if al is not None and len(al):
            for row in al[al["вид"] == vname].itertuples(index=False):
                start, end = pd.Timestamp(row[1]), pd.Timestamp(row[2])
                episodes.append(
                    {
                        "start": start,
                        "end": end,
                        "hours": float(row[3]),
                        "peak": _finite(row[4]),
                        "active": bool(start <= at < end),
                    }
                )

        alarm_sensors: List[Tuple[str, float]] = []
        if alarm_now and errors is not None:
            ep = next((e for e in episodes if e["active"]), None)
            if ep is not None:
                part = errors.loc[(errors.index >= ep["start"]) & (errors.index <= at)]
                if len(part):
                    top = part.quantile(0.9).dropna().nlargest(3)
                    alarm_sensors = [(c, float(v)) for c, v in top.items() if v > 0]

        # ---- оценка каждого числового датчика на at
        sensors: Dict[str, SensorEval] = {}
        checked_set = set(checked)
        cond_set = set(lm.conditions) | {lm.run_col}
        main_set = {c for c, _ in alarm_sensors}
        blank_cols = set(
            cfg.get("blank_cols") or []
        )  # модель месяца их не проверяет (мало данных при обучении)
        t1, t2, t3 = self.levels
        for c in numeric:
            if c in checked_set:
                se = SensorEval(c, "checked")
            elif c in cond_set:
                sensors[c] = SensorEval(c, "condition", reason="режимный параметр: задаёт режим работы котла")
                continue
            else:
                sensors[c] = SensorEval(c, "none", reason="нет оценки")
                continue
            sensors[c] = se
            if exp is not None and at in exp.index and (c, "ожидание") in exp.columns:
                se.fact = _finite(exp.at[at, (c, "факт")])
                se.expected = _finite(exp.at[at, (c, "ожидание")])
                se.spread = _finite(exp.at[at, (c, "разброс")])
            if se.expected is not None and se.spread is not None:
                q = _finite(lm.q.get(c))
                if q is not None:
                    se.low, se.high = se.expected - q * se.spread, se.expected + q * se.spread
            if not_scored:
                se.reason = not_scored
                continue
            if c in blank_cols:
                se.reason = "мало данных по датчику за год — норма пока не определена"
                continue
            if c in frozen_now and c in self._sensor_stats()["cleaned"]:
                se.reason = f"значение не меняется {frozen_now[c]} ч подряд — возможен отказ датчика"
                continue
            now = _finite(errors.at[at, c]) if errors is not None else None
            if now is None:
                if pd.isna(hist.at[at, c]):
                    se.reason = "нет данных за этот час"
                elif exp is not None and se.expected is None:
                    se.reason = "нетипичный режим — нормы для него нет"
                else:
                    se.reason = "значение недоступно после очистки или не хватает входных данных"
                continue
            se.evaluated = True
            se.ratio_now = now
            se.ratio = _finite(errors_smooth.at[at, c])
            x = se.ratio if se.ratio is not None else now
            se.level = "A" if x >= t3 else "B" if x >= t2 else "V" if x >= t1 else "G"
            if shares is not None and at in shares.index and c in shares.columns:
                se.share = _finite(shares.at[at, c])
            se.main_in_alarm = c in main_set

        from shared.telemetry.mechanism_states import current_state_checks

        window = hist.loc[at - pd.Timedelta(hours=self.window_h - 1) : at, numeric + text]
        health_start = hist.index[0] if lm is final else max(hist.index[0], at.to_period("M").start_time)
        if cfg.get("available_at"):
            health_start = max(health_start, pd.Timestamp(cfg["available_at"]))
        if cfg.get("trained_until"):
            health_start = max(
                health_start, pd.Timestamp(cfg["trained_until"]).floor("h") + pd.Timedelta(hours=1)
            )
        return Evaluation(
            at=at,
            lm=lm,
            hist=hist,
            window=window,
            numeric=numeric,
            text=text,
            mode=mode,
            ratio=ratio,
            alarm=alarm,
            health=health,
            errors=errors,
            errors_smooth=errors_smooth,
            expected=exp,
            episodes=episodes,
            sensors=sensors,
            frozen_hours=frozen_now,
            missing=list(r.missing),
            mode_now=mode_now,
            ratio_now=ratio_now,
            alarm_now=alarm_now,
            health_now=health_now,
            kos=kos.details() if kos and scored_mode.iloc[-1] else None,
            health_method=method(self),
            not_scored_reason=not_scored,
            alarm_sensors=alarm_sensors,
            health_window_start=health_start,
            history_start=h0,
            score_now=(
                _finite(hourly[(vname, "сглаженная")].iloc[-1])
                if ratio_now is not None and (vname, "сглаженная") in hourly
                else None
            ),
            threshold_now=(
                _finite(hourly[(vname, "порог")].iloc[-1])
                if ratio_now is not None and (vname, "порог") in hourly
                else None
            ),
            state_checks=current_state_checks(r, at),
        )

    # ---------------------------------------------------------------- описание модели для API
    def model_info(self, lm=None) -> Dict[str, Any]:
        lm = lm or self.model()
        cfg, view = lm.cfg, lm.view
        quality = view.get("качество на проверке") or {}
        return {
            "folder": lm.folder.name,
            "title": cfg.get("title"),
            "core": cfg.get("core"),
            "view": view.get("name"),
            "views": [v.get("name") for v in cfg.get("views", [])],
            "topSensors": int(view.get("top", 1)),
            "threshold": _finite(view.get("thr")),
            "trainedUntil": cfg.get("trained_until"),
            "created": cfg.get("created"),
            "smoothHours": cfg.get("smooth_steps"),
            "persistHours": cfg.get("persist_steps"),
            "startupHours": cfg.get("startup_steps"),
            "runColumn": lm.run_col,
            "checkedSensors": len(lm.checked),
            "conditionSensors": lm.conditions,
            "mechanismStates": [
                {"column": c, "usual": dict(lm.bools).get(c)} for c in sorted(lm.state_columns)
            ],
            "quality": {
                k: (v if isinstance(v, (str, int)) or v is None else _finite(v)) for k, v in quality.items()
            },
            "healthMethod": method(self),
            "spikeMasking": bool(cfg.get("dashboard_mask_spikes", False)),
            "levelThresholds": {"V": self.levels[0], "B": self.levels[1], "A": self.levels[2]},
            "historyHours": self.history_h,
            "windowHours": self.window_h,
            "monthModels": (
                [] if getattr(lm, "inference_paused", False) else [str(m) for m in sorted(self.months())]
            ),
            "monthModelsDir": str(self._months_root) if self._months_root else None,
        }


def regressor_settings(service):
    return dict(view=service.view_name,
                history_hours=getattr(service, "history_h", None),
                window_hours=getattr(service, "window_h", None),
                model_unit=getattr(service, "model_unit", None),
                health_method=method(service),
                health_good=getattr(service,"health_good",None),
                health_zero=getattr(service,"health_zero",None),
                levels=getattr(service, "levels", None))
