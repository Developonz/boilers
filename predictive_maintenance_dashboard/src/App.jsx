/**
 * Предиктивный дашборд — главный компонент React.
 *
 * Все блоки работают на данных Python/FastAPI бэкенда; норма, отклонения, уровни и коэффициент технического состояния
 * считает модель аномалий на выбранный момент — фильтр «Момент» в шапке, по умолчанию конец файла.
 * Тексты интерфейса — для эксплуатации, без терминов модели:
 *   Детализация — коэффициент технического состояния, коэффициенты отклонения параметров, предупреждения,
 *                состояния механизмов, диагностика каналов;
 *   Параметры  — поиск, фильтры, сортировка, переход к деталям;
 *   Алерты     — тревоги по котлу и параметры вне нормы режима;
 *   Модальное окно — оценка параметра, график с нормой режима, рекомендация.
 */
import React, {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import "./styles.css";
import { authFetch } from "./lib/auth";
import { fetchCalculation, waitForCalculation } from "./lib/calculations";
import { DashboardSkeleton } from "./components/LoadingBlocks";
import ExpertReview, { ModelAccuracy } from "./ExpertReview";
import Icon from "./components/Icon";
import {
  StationTabs,
  BoilerStrip,
  PanelHeader,
  QuickTrends,
} from "./components/PlantNavigation";
import AttentionPanel from "./components/AttentionPanel";
import HistoryChart from "./components/HistoryChart";
import OperatingState from "./components/OperatingState";
import FleetOverview from "./components/FleetOverview";
import RiskDistribution from "./components/RiskDistribution";
import RejectedParameters from "./components/RejectedParameters";

// ============================================================================
// Конфигурация
// ============================================================================

// ============================================================================
// Конфигурация
// ============================================================================
// Ссылка на другой дашборд в шапке (пока фиктивная): VITE_OTHER_DASHBOARD_URL / VITE_OTHER_DASHBOARD_LABEL при сборке
const ENV = (import.meta && import.meta.env) || {};
const OTHER_DASHBOARD = {
  url: ENV.VITE_OTHER_DASHBOARD_URL || "#",
  label: ENV.VITE_OTHER_DASHBOARD_LABEL || "Другой дашборд",
};
// Границы коэффициента отклонения (если бэкенд не передал свои)
const DEFAULT_LEVEL_THRESHOLDS = { V: 1, B: 2, A: 3 };

function ClassifierRisk({ data }) {
  if (data?.kind === "lifetime") {
    const valid = data.status === "ok" && isNum(data.hours);
    const hours = Number(data.hours);
    const value = valid
      ? hours >= 48
        ? `${formatValue(hours / 24, 1)} дн.`
        : `${formatValue(hours, 0)} ч`
      : "Нет оценки";
    const interval =
      isNum(data.lowerHours) && isNum(data.upperHours)
        ? ` Интервал 10–90%: ${formatValue(data.lowerHours, 0)}–${formatValue(data.upperHours, 0)} ч.`
        : "";
    return (
      <div
        className="is-big"
        title={
          valid
            ? `Медианный срок от выбранного момента.${interval}`
            : data.reason || "Нет оценки срока"
        }
      >
        <span>Время до аварии</span>
        <strong>{value}</strong>
      </div>
    );
  }
  const assessed = data?.status === "ok" && typeof data.risk === "boolean";
  const label = assessed ? (data.risk ? "Есть" : "Нет") : "Нет оценки";
  const horizon = data?.horizonHours;
  const span = horizon
    ? horizon % 24 === 0
      ? `${horizon / 24} дн.`
      : `${horizon} ч`
    : "не задан";
  return (
    <div
      className="is-big"
      title={
        assessed
          ? `Предаварийный риск, горизонт ${span}.`
          : data?.reason || "Классификатор не подключён"
      }
    >
      <span>Оценка риска · {span}</span>
      <strong
        className={assessed ? (data.risk ? "tone-red" : "tone-green") : ""}
      >
        {assessed
          ? data.risk
            ? "Есть риск аварии"
            : "Риск не выявлен"
          : label}
      </strong>
    </div>
  );
}

function dashboardCacheKey(tppId, kaId, asOf) {
  return `${tppId}:${kaId}:${asOf || "end"}`;
}

/** ISO-время бэкенда (без часового пояса) -> значение поля datetime-local. */
function toInputValue(iso) {
  return iso ? String(iso).slice(0, 16) : "";
}

/** Базовый адрес API: всегда тот же origin, что и страница (SPA отдаёт тот же backend).
 *  Важно: не подставлять http://<host>:8000 — со страницы, открытой через HTTPS-прокси
 *  (443), браузер заблокирует такие запросы как mixed content.
 *  Если API живёт на отдельном адресе — задайте VITE_API_BASE при сборке. */
function resolveApiBase() {
  if (typeof window !== "undefined" && window.location) {
    const { protocol } = window.location;
    if (protocol === "http:" || protocol === "https:") return "";
  }
  return "http://localhost:8000";
}

const API_BASE =
  (import.meta && import.meta.env && import.meta.env.VITE_API_BASE) ||
  resolveApiBase();

const RISK_INFO = {
  A: {
    label: "А",
    name: "критический",
    className: "risk-a",
    barClass: "bar-a",
  },
  B: { label: "Б", name: "высокий", className: "risk-b", barClass: "bar-b" },
  V: { label: "В", name: "значимый", className: "risk-v", barClass: "bar-v" },
  G: { label: "Г", name: "норма", className: "risk-g", barClass: "bar-g" },
  N: { label: "—", name: "нет оценки", className: "risk-n", barClass: "bar-n" },
};

const RISK_LEVELS = ["A", "B", "V", "G", "N"];
const ALERT_LEVELS = ["A", "B", "V"];

const SORT_OPTIONS = [
  { value: "risk", label: "По отклонению" },
  { value: "change", label: "По изменению" },
  { value: "name", label: "По названию" },
  { value: "current", label: "По значению" },
  { value: "category", label: "По категории" },
];

// ============================================================================
// Хелперы форматирования (устойчивы к null / NaN / строкам)
// ============================================================================
function isNum(value) {
  return (
    value !== null &&
    value !== undefined &&
    value !== "" &&
    Number.isFinite(Number(value))
  );
}

function formatValue(value, digits = 2) {
  if (value === null || value === undefined || value === "") return "--";
  if (!isNum(value)) return String(value);
  const num = Number(value);
  if (Math.abs(num) >= 10000) {
    return num.toLocaleString("ru-RU", { maximumFractionDigits: digits });
  }
  return num.toLocaleString("ru-RU", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

function formatSigned(value, digits = 2) {
  if (!isNum(value)) return "--";
  const num = Number(value);
  return `${num > 0 ? "+" : ""}${formatValue(num, digits)}`;
}

function formatPercent(value, digits = 1) {
  if (!isNum(value)) return "--";
  return `${formatSigned(value, digits)} %`;
}

function formatDateTime(iso) {
  if (!iso) return "--";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return String(iso);
  return date.toLocaleString("ru-RU", {
    day: "2-digit",
    month: "2-digit",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function formatTime(iso) {
  if (!iso) return "--";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return String(iso);
  return date.toLocaleTimeString("ru-RU", {
    hour: "2-digit",
    minute: "2-digit",
  });
}

function trendClass(direction) {
  if (direction === "increasing") return "trend-up";
  if (direction === "decreasing") return "trend-down";
  return "trend-flat";
}

function riskOf(level) {
  return RISK_INFO[level] || RISK_INFO.N;
}

function formatRatio(value, digits = 2) {
  return isNum(value) ? `×${formatValue(value, digits)}` : "—";
}

/** Норма режима или пометка «режимный параметр» / «—». */
function normLabel(parameter) {
  if (parameter?.norm?.label) return parameter.norm.label;
  return parameter?.model?.roleLabel || "—";
}

async function apiError(response) {
  try {
    const payload = await response.json();
    if (payload?.detail) return String(payload.detail);
    if (payload?.error) return String(payload.error);
  } catch {
    // Ответ мог быть не JSON.
  }
  return `Сервер вернул код ${response.status}`;
}

/** Короткая строка оценки для карточек параметров. */
function ModelNote({ parameter }) {
  const model = parameter?.model;
  if (!model) return null;
  if (!model.evaluated) {
    return (
      <p className="sensor-model-note is-muted">
        {model.notEvaluatedReason || model.roleLabel}
      </p>
    );
  }
  return (
    <p className="sensor-model-note">
      Ожидаемое {formatValue(model.expected, 2)} {parameter.unit} · отклонение{" "}
      {formatRatio(model.errorRatio)}
    </p>
  );
}

// ============================================================================
// Базовые элементы интерфейса
// ============================================================================

/** Badge — индикатор уровня риска. */
function Badge({ level, suppressed = false }) {
  if (suppressed)
    return (
      <span
        className="badge badge-reviewed"
        title="Тревога опровергнута экспертом до смены модели"
      >
        Опровергнуто
      </span>
    );
  const risk = riskOf(level);
  return (
    <span
      className={`badge ${risk.className}`}
      title={`Уровень «${risk.label}» — ${risk.name}`}
    >
      {risk.label}
    </span>
  );
}

function LoadingSpinner({ text = "Загрузка данных..." }) {
  return (
    <div className="loading-spinner">
      <div className="spinner" />
      <p>{text}</p>
    </div>
  );
}

function ErrorMessage({ message, onRetry }) {
  return (
    <div className="error-message">
      <Icon name="warning" size={22} />
      <p>{message}</p>
      {onRetry && (
        <button type="button" onClick={onRetry}>
          Повторить
        </button>
      )}
    </div>
  );
}

function EmptyState({ text }) {
  return (
    <div className="alerts-empty">
      <span className="empty-rule" />
      <p>{text}</p>
    </div>
  );
}

/** Подпись диапазона коэффициента отклонения для буквы (А ≥ 3, Б 2–3, В 1–2, Г < 1). */
function levelRange(level, thresholds) {
  const t = { ...DEFAULT_LEVEL_THRESHOLDS, ...(thresholds || {}) };
  const f = (x) => String(x).replace(".", ",");
  if (level === "A") return `≥ ${f(t.A)}`;
  if (level === "B") return `${f(t.B)}–${f(t.A)}`;
  if (level === "V") return `${f(t.V)}–${f(t.B)}`;
  if (level === "G") return `< ${f(t.V)}`;
  return "нет оценки";
}

/** RiskBars — распределение параметров по коэффициенту отклонения от нормы режима. */
function RiskBars({ byRisk, activeRisk, onSelect, thresholds }) {
  return (
    <RiskDistribution
      counts={byRisk}
      active={activeRisk}
      onSelect={onSelect}
      range={(level) => levelRange(level, thresholds)}
    />
  );
}

/** CategoryBlocks — сводка по категориям параметров (кликабельно). */
function CategoryBlocks({ categories, activeCategory, onSelect }) {
  if (!categories || categories.length === 0) {
    return <EmptyState text="Категории параметров не определены" />;
  }
  return (
    <div className="category-grid">
      {categories.map((category) => {
        const isActive = activeCategory === category.category;
        return (
          <button
            key={category.category}
            type="button"
            className={`category-card ${isActive ? "is-active" : ""}`}
            onClick={() => onSelect(isActive ? "all" : category.category)}
            title={`Показать параметры категории «${category.label}»`}
          >
            <div className="category-card-header">
              <span className="category-card-title">{category.label}</span>
              <Badge level={category.worstRisk} />
            </div>
            <p className="category-card-value">{category.total}</p>
            <p className="category-card-note">
              параметров
              {category.alerts > 0
                ? ` • ${category.alerts} с отклонениями`
                : category.evaluated
                  ? " • отклонений нет"
                  : ""}
            </p>
          </button>
        );
      })}
    </div>
  );
}

/** MiniChart — значения по часам и коридор нормы режима (ожидание ± обычная ошибка × разброс). */
function MiniChart({ timeline, unit = "" }) {
  const points = useMemo(
    () => (Array.isArray(timeline) ? timeline.filter(Boolean) : []),
    [timeline],
  );
  const values = points
    .filter((point) => isNum(point.value))
    .map((point) => Number(point.value));

  if (values.length === 0) {
    return (
      <div className="mini-chart-empty">Нет данных для построения графика</div>
    );
  }

  const W = 720;
  const H = 240;
  const pad = { top: 20, right: 18, bottom: 30, left: 66 };
  const innerW = W - pad.left - pad.right;
  const innerH = H - pad.top - pad.bottom;

  const bounds = [...values];
  points.forEach((point) => {
    ["low", "high", "expected"].forEach((key) => {
      if (isNum(point[key])) bounds.push(Number(point[key]));
    });
  });
  let lo = Math.min(...bounds);
  let hi = Math.max(...bounds);
  if (hi - lo < 1e-9) {
    lo -= 1;
    hi += 1;
  }
  const margin = (hi - lo) * 0.06;
  lo -= margin;
  hi += margin;
  const span = hi - lo;
  const x = (index) =>
    pad.left +
    (points.length === 1 ? innerW / 2 : (index / (points.length - 1)) * innerW);
  const y = (value) =>
    pad.top + innerH - ((Number(value) - lo) / span) * innerH;

  // Отрезки подряд идущих часов, где поле есть (котёл стоял или оценки не было — разрыв)
  const runs = (has) => {
    const result = [];
    let current = [];
    points.forEach((point, index) => {
      if (has(point)) {
        current.push(index);
      } else if (current.length) {
        result.push(current);
        current = [];
      }
    });
    if (current.length) result.push(current);
    return result;
  };
  const halfStep = Math.max(3, innerW / Math.max(points.length - 1, 1) / 2);
  const corridor = runs((point) => isNum(point.low) && isNum(point.high)).map(
    (idx) => {
      if (idx.length === 1) {
        const i = idx[0];
        return (
          `M${x(i) - halfStep},${y(points[i].high)} L${x(i) + halfStep},${y(points[i].high)} ` +
          `L${x(i) + halfStep},${y(points[i].low)} L${x(i) - halfStep},${y(points[i].low)} Z`
        );
      }
      const top = idx
        .map(
          (i, k) =>
            `${k ? "L" : "M"}${x(i).toFixed(2)},${y(points[i].high).toFixed(2)}`,
        )
        .join(" ");
      const bottom = [...idx]
        .reverse()
        .map((i) => `L${x(i).toFixed(2)},${y(points[i].low).toFixed(2)}`)
        .join(" ");
      return `${top} ${bottom} Z`;
    },
  );
  const linePath = (key) =>
    runs((point) => isNum(point[key]))
      .map((idx) =>
        idx
          .map(
            (i, k) =>
              `${k ? "L" : "M"}${x(i).toFixed(2)},${y(points[i][key]).toFixed(2)}`,
          )
          .join(" "),
      )
      .join(" ");
  const valuePath = linePath("value");
  const expectedPath = linePath("expected");
  const isOutside = (point) =>
    isNum(point.value) &&
    isNum(point.low) &&
    isNum(point.high) &&
    (Number(point.value) < Number(point.low) ||
      Number(point.value) > Number(point.high));
  const outsideCount = points.filter(isOutside).length;
  const gridValues = [hi, (hi + lo) / 2, lo];
  const digits = (value) => (Math.abs(value) >= 100 ? 0 : 2);

  return (
    <div className="chart-wrap">
      <svg
        className="mini-chart"
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label="График параметра и нормы режима"
      >
        {corridor.map((d, index) => (
          <path key={`corridor-${index}`} className="chart-corridor" d={d} />
        ))}

        {gridValues.map((value, index) => (
          <g key={`grid-${index}`}>
            <line
              className="chart-grid"
              x1={pad.left}
              y1={y(value)}
              x2={W - pad.right}
              y2={y(value)}
            />
            <text
              className="chart-axis-label"
              x={pad.left - 10}
              y={y(value) + 4}
              textAnchor="end"
            >
              {value.toFixed(digits(value))}
            </text>
          </g>
        ))}

        {expectedPath && <path className="chart-expected" d={expectedPath} />}
        <path className="chart-line" d={valuePath} />

        {points.map((point, index) =>
          isNum(point.value) ? (
            <circle
              key={`point-${index}`}
              className={`chart-dot ${isOutside(point) ? "is-out" : ""}`}
              cx={x(index)}
              cy={y(point.value)}
              r={points.length > 40 ? 2.4 : 4.2}
            >
              <title>
                {formatDateTime(point.time)} — {formatValue(point.value, 2)}{" "}
                {unit}
                {isNum(point.expected)
                  ? `\nожидание ${formatValue(point.expected, 2)} ${unit}`
                  : ""}
                {isNum(point.low)
                  ? `\nнорма режима ${formatValue(point.low, 2)}…${formatValue(point.high, 2)}`
                  : ""}
                {isNum(point.error)
                  ? `\nотклонение ${formatRatio(point.error)} от обычного`
                  : ""}
              </title>
            </circle>
          ) : null,
        )}

        <text className="chart-axis-label" x={pad.left} y={H - 8}>
          {formatDateTime(points[0].time)}
        </text>
        <text
          className="chart-axis-label"
          x={W - pad.right}
          y={H - 8}
          textAnchor="end"
        >
          {formatDateTime(points[points.length - 1].time)}
        </text>
      </svg>
      <p className="chart-caption">
        Часов: {points.length} • минимум {formatValue(Math.min(...values), 2)}{" "}
        {unit} • максимум {formatValue(Math.max(...values), 2)} {unit}
        {corridor.length
          ? ` • полоса — норма для текущего режима, пунктир — ожидаемое значение; вне нормы: ${outsideCount} ч`
          : " • норма для этого параметра не задаётся"}
      </p>
    </div>
  );
}

/** Компактный график для сводных карточек и каталога датчиков. */
function Sparkline({
  values = [],
  tone = "blue",
  label = "Динамика показателя",
}) {
  const points = (Array.isArray(values) ? values : [])
    .filter(isNum)
    .map(Number);
  if (points.length < 2) return <div className="sparkline-placeholder" />;
  const width = 180;
  const height = 52;
  const min = Math.min(...points);
  const max = Math.max(...points);
  const span = max - min || 1;
  const coords = points.map((value, index) => ({
    x: (index / (points.length - 1)) * width,
    y: 5 + (height - 10) * (1 - (value - min) / span),
  }));
  const line = coords
    .map(
      (point, index) =>
        `${index ? "L" : "M"}${point.x.toFixed(1)},${point.y.toFixed(1)}`,
    )
    .join(" ");
  const area = `${line} L${width},${height} L0,${height} Z`;
  return (
    <svg
      className={`sparkline sparkline-${tone}`}
      viewBox={`0 0 ${width} ${height}`}
      role="img"
      aria-label={label}
    >
      <path className="sparkline-area" d={area} />
      <path className="sparkline-line" d={line} />
      <circle
        className="sparkline-last"
        cx={coords[coords.length - 1].x}
        cy={coords[coords.length - 1].y}
        r="3.2"
      />
    </svg>
  );
}

/** Цвет коэффициента технического состояния: < 50 — тревога, < 75 — внимание. */
function healthTone(score) {
  if (!isNum(score)) return "blue";
  if (Number(score) < 50) return "red";
  if (Number(score) < 75) return "amber";
  return "green";
}

/** Первая страница — единая сводка по всем станциям. */

function levelTone(level) {
  if (level === "A") return "red";
  if (level === "B" || level === "V") return "amber";
  if (level === "G") return "green";
  return "blue";
}

function SensorCard({ parameter, onSelect }) {
  const isNumeric = parameter.type === "numeric";
  const tone = levelTone(parameter.riskLevel);
  const span =
    isNum(parameter.max) && isNum(parameter.min)
      ? Number(parameter.max) - Number(parameter.min)
      : 0;
  const position =
    span > 0 && isNum(parameter.current)
      ? Math.max(
          3,
          Math.min(
            97,
            ((Number(parameter.current) - Number(parameter.min)) / span) * 100,
          ),
        )
      : 50;
  return (
    <article
      className={`sensor-card tone-${tone}`}
      tabIndex={0}
      role="button"
      onClick={() => onSelect(parameter.name)}
      onKeyDown={(event) => event.key === "Enter" && onSelect(parameter.name)}
    >
      <div className="sensor-card-head">
        <span className="sensor-category">{parameter.categoryLabel}</span>
        <Badge
          level={parameter.riskLevel}
          suppressed={parameter.alarmSuppressed}
        />
      </div>
      <h3>{parameter.name}</h3>
      <div className="sensor-reading">
        <strong>
          {isNumeric
            ? formatValue(parameter.current, 2)
            : parameter.currentLabel || parameter.current || "--"}
        </strong>
        {isNumeric && parameter.unit ? <span>{parameter.unit}</span> : null}
      </div>
      {isNumeric ? (
        <>
          <Sparkline
            values={parameter.sparkline}
            tone={tone}
            label={`Динамика ${parameter.name}`}
          />
          <div className="sensor-range" aria-label="Положение в диапазоне">
            <span style={{ left: `${position}%` }} />
          </div>
        </>
      ) : (
        <div
          className={`sensor-state-visual ${parameter.unusual && !parameter.alarmSuppressed ? "is-unusual" : ""}`}
        >
          <i />{" "}
          {parameter.usualState
            ? `Обычное состояние: ${parameter.usualState}`
            : "Состояние механизма"}
        </div>
      )}
      <div className="sensor-card-foot">
        <span>
          {isNumeric
            ? parameter.norm
              ? `норма: ${parameter.norm.label}`
              : `${formatValue(parameter.min, 1)} — ${formatValue(parameter.max, 1)} ${parameter.unit}`
            : "Дискретный канал"}
        </span>
        <span className={trendClass(parameter.trendDirection)}>
          {isNumeric
            ? formatPercent(parameter.changePct)
            : parameter.trendLabel || "стабильно"}
        </span>
      </div>
      {isNumeric && <ModelNote parameter={parameter} />}
    </article>
  );
}

/** KPICard — карточка ключевого показателя (клик открывает детали). */
function AlertList({
  alerts,
  onSelect,
  filter,
  onFilterChange,
  compact = false,
}) {
  const list = alerts || [];
  const [localFilter, setLocalFilter] = useState("all");
  const [query, setQuery] = useState("");
  const [category, setCategory] = useState("all");
  const [sort, setSort] = useState("priority");
  const activeFilter = filter ?? localFilter;

  const updateFilter = (level) => {
    if (onFilterChange) onFilterChange(level);
    else setLocalFilter(level);
  };

  const categories = useMemo(() => {
    const values = new Map();
    list.forEach((alert) => {
      if (alert.category)
        values.set(alert.category, alert.categoryLabel || alert.category);
    });
    return Array.from(values, ([value, label]) => ({ value, label })).sort(
      (a, b) => a.label.localeCompare(b.label, "ru"),
    );
  }, [list]);

  const filtered = useMemo(() => {
    const normalizedQuery = query.trim().toLowerCase();
    const riskWeight = { A: 4, B: 3, V: 2, G: 1 };
    const result = list.filter((alert) => {
      if (activeFilter !== "all" && alert.riskLevel !== activeFilter)
        return false;
      if (category !== "all" && alert.category !== category) return false;
      if (normalizedQuery) {
        const searchable = [
          alert.parameter,
          alert.message,
          alert.categoryLabel,
          alert.recommendation,
          ...(alert.reasons || []),
          ...(alert.sensors || []).map((sensor) => sensor.name),
        ]
          .join(" ")
          .toLowerCase();
        if (!searchable.includes(normalizedQuery)) return false;
      }
      return true;
    });

    return [...result].sort((a, b) => {
      if (sort === "change")
        return (
          Math.abs(Number(b.changePct) || 0) -
          Math.abs(Number(a.changePct) || 0)
        );
      if (sort === "name")
        return String(a.parameter).localeCompare(String(b.parameter), "ru");
      const levelDifference =
        (riskWeight[b.riskLevel] || 0) - (riskWeight[a.riskLevel] || 0);
      if (levelDifference) return levelDifference;
      const kindDifference =
        Number(b.kind === "model") - Number(a.kind === "model");
      return (
        kindDifference ||
        (Number(b.riskScore) || 0) - (Number(a.riskScore) || 0)
      );
    });
  }, [list, activeFilter, category, query, sort]);

  const counts = ALERT_LEVELS.reduce((acc, level) => {
    acc[level] = list.filter((a) => a.riskLevel === level).length;
    return acc;
  }, {});

  const visible = filtered;

  const filtersActive =
    activeFilter !== "all" || category !== "all" || query.trim();

  const resetFilters = () => {
    updateFilter("all");
    setQuery("");
    setCategory("all");
    setSort("priority");
  };

  if (list.length === 0) {
    return <EmptyState text="Активных предупреждений нет" />;
  }

  return (
    <div
      className={`alerts-panel ${compact ? "alerts-panel-compact" : "alerts-full"}`}
    >
      <div className="alerts-filter-panel">
        <div
          className="filter-row"
          aria-label="Фильтр по уровню предупреждения"
        >
          <button
            type="button"
            className={`chip ${activeFilter === "all" ? "is-active" : ""}`}
            onClick={() => updateFilter("all")}
          >
            Все ({list.length})
          </button>
          {ALERT_LEVELS.map((level) => (
            <button
              key={level}
              type="button"
              className={`chip alert-filter-${level.toLowerCase()} ${activeFilter === level ? "is-active" : ""}`}
              onClick={() => updateFilter(level)}
            >
              {riskOf(level).name} · {riskOf(level).label} ({counts[level]})
            </button>
          ))}
        </div>

        <div className="alerts-toolbar">
          <label className="search-field alert-search">
            <span className="sr-only">Поиск предупреждения</span>
            <input
              type="search"
              placeholder="Поиск по параметру, причине или рекомендации…"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
            />
          </label>

          <label className="select-field">
            <span>Категория</span>
            <select
              value={category}
              onChange={(event) => setCategory(event.target.value)}
            >
              <option value="all">Все категории</option>
              {categories.map((item) => (
                <option key={item.value} value={item.value}>
                  {item.label}
                </option>
              ))}
            </select>
          </label>

          <label className="select-field">
            <span>Сортировка</span>
            <select
              value={sort}
              onChange={(event) => setSort(event.target.value)}
            >
              <option value="priority">Сначала критические</option>
              <option value="change">По величине изменения</option>
              <option value="name">По названию</option>
            </select>
          </label>

          {filtersActive && (
            <button
              type="button"
              className="action-button alert-reset"
              onClick={resetFilters}
            >
              Сбросить
            </button>
          )}
        </div>
      </div>

      <div className="alerts-result-line" aria-live="polite">
        <span>
          Найдено <strong>{filtered.length}</strong> из {list.length}
        </span>
      </div>

      {visible.length === 0 ? (
        <EmptyState text="По выбранным фильтрам предупреждений нет" />
      ) : (
        <div className="alerts-list">
          {visible.map((alert) => (
            <article
              key={alert.id}
              className={`alert-item alert-${alert.riskLevel.toLowerCase()}`}
            >
              <div className="alert-severity" aria-hidden="true">
                <Icon name="warning" size={15} />
              </div>
              <div className="alert-body">
                <div className="alert-heading">
                  <div className="alert-title">
                    <span className="alert-category">
                      {alert.categoryLabel || "Телеметрия"}
                    </span>
                    <h3>{alert.parameter}</h3>
                  </div>
                  <div className="alert-tags">
                    <Badge level={alert.riskLevel} />
                    {alert.isKpi ? <span className="tag">KPI</span> : null}
                  </div>
                </div>

                <p className="alert-message">{alert.message}</p>
                {alert.kind === "model" && alert.sensors?.length > 0 && (
                  <div className="alert-sensors">
                    <span>Главные параметры:</span>
                    {alert.sensors.map((sensor) => (
                      <button
                        type="button"
                        key={sensor.column}
                        onClick={() => onSelect(sensor.name)}
                      >
                        {sensor.name}{" "}
                        <strong>{formatRatio(sensor.ratio, 1)}</strong>
                      </button>
                    ))}
                  </div>
                )}
                {alert.recommendation && (
                  <p className="alert-recommendation">
                    <span>Рекомендация: </span>
                    {alert.recommendation}
                  </p>
                )}
                {alert.equipment?.length > 0 && (
                  <p className="alert-equipment">
                    <span>Оборудование: </span>
                    {alert.equipment
                      .map((eq) => eq.name + (eq.code ? ` (${eq.code})` : ""))
                      .join(", ")}
                  </p>
                )}

                {alert.kind === "classifier" ? (
                  <div className="alert-footer">
                    <div className="alert-reading">
                      <span>Горизонт оценки</span>
                      <strong>{alert.horizonHours} ч</strong>
                    </div>
                    <div className="alert-reading">
                      <span>Устойчивое превышение</span>
                      <strong>не менее {alert.persistHours} ч</strong>
                    </div>
                  </div>
                ) : alert.kind === "model" ? (
                  <div className="alert-footer">
                    <div className="alert-reading">
                      <span>
                        {alert.valueLabel ||
                          "Коэффициент технического состояния"}
                      </span>
                      <strong>
                        {isNum(alert.value)
                          ? formatValue(alert.value, 0)
                          : "--"}{" "}
                        <small>из 100</small>
                      </strong>
                    </div>
                    <div className="alert-reading">
                      <span>Длительность</span>
                      <strong>
                        {isNum(alert.hours) ? `${alert.hours} ч` : "—"}
                      </strong>
                    </div>
                  </div>
                ) : (
                  <div className="alert-footer">
                    <div className="alert-reading">
                      <span>Текущее значение</span>
                      <strong>
                        {formatValue(alert.value, 2)}{" "}
                        <small>{alert.unit}</small>
                      </strong>
                    </div>
                    <div className="alert-reading">
                      <span>От ожидания для режима</span>
                      <strong
                        className={
                          Number(alert.deviation) < 0
                            ? "trend-down"
                            : "trend-up"
                        }
                      >
                        {formatSigned(alert.deviation, 2)}{" "}
                        <small>{alert.unit}</small>
                      </strong>
                    </div>
                    <div className="alert-reading">
                      <span>Норма режима</span>
                      <strong>{alert.norm?.label || "—"}</strong>
                    </div>
                    <button
                      type="button"
                      className="alert-open"
                      onClick={() => onSelect(alert.parameter)}
                    >
                      Открыть параметр <Icon name="chevron" size={14} />
                    </button>
                  </div>
                )}
              </div>
            </article>
          ))}
        </div>
      )}
    </div>
  );
}

/** StateCards — состояния механизмов (дымососы, вентиляторы и т.п.). */
function StateCards({ states, onSelect }) {
  if (!states || states.length === 0) {
    return <EmptyState text="Нет данных о состоянии механизмов" />;
  }
  return (
    <div className="state-grid">
      {states.map((state) => (
        <article
          key={state.column}
          className="state-card"
          role="button"
          tabIndex={0}
          onClick={() => onSelect(state.name)}
          onKeyDown={(event) => {
            if (event.key === "Enter" || event.key === " ") {
              event.preventDefault();
              onSelect(state.name);
            }
          }}
          title="Открыть детали"
        >
          <div className="state-card-header">
            <span className="state-card-name">{state.name}</span>
            <span
              className={`state-code ${state.type === "categorical" ? "is-text" : ""} ${state.unusual && !state.alarmSuppressed ? "is-unusual" : ""}`}
            >
              {state.currentLabel || "--"}
            </span>
          </div>
          <p className="state-card-note">
            {state.usualState ? `Обычное состояние: ${state.usualState}` : "—"}
          </p>
          <p
            className={`state-card-note ${state.unusual && !state.alarmSuppressed ? "trend-up" : "trend-flat"}`}
          >
            {state.alarmSuppressed
              ? "Тревога опровергнута экспертом"
              : state.unusual
                ? "Не в обычном состоянии"
                : state.usualState
                  ? "В обычном состоянии"
                  : "—"}
          </p>
        </article>
      ))}
    </div>
  );
}

/** DiagnosticsPanels — каналы без изменения значения и каналы без данных. */
function DiagnosticsPanels({ frozen, unavailable, missing, onSelect }) {
  const empty = [...(unavailable || []), ...(missing || [])];
  const hasFrozen = frozen && frozen.length > 0;
  if (!hasFrozen && empty.length === 0) {
    return (
      <EmptyState text="Каналов без изменения значения и каналов без данных нет" />
    );
  }
  return (
    <div className="diagnostics-grid">
      {hasFrozen && (
        <div className="diagnostics-card">
          <div className="diagnostics-header">
            <span className="diagnostics-title">
              Каналы без изменения значения
            </span>
            <span className="diagnostics-count">{frozen.length}</span>
          </div>
          <p className="diagnostics-note">
            Значение не меняется ≥ 24 ч при работе котла у датчика, который
            обычно меняется каждый час, — возможен отказ датчика. Такие значения
            в оценку не берутся.
          </p>
          <ul className="diagnostics-list">
            {frozen.map((item) => (
              <li key={item.name}>
                <button type="button" onClick={() => onSelect(item.name)}>
                  {item.name}
                </button>
                <span>
                  {formatValue(item.value, 2)} {item.unit} · {item.hours} ч
                </span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {empty.length > 0 && (
        <div className="diagnostics-card">
          <div className="diagnostics-header">
            <span className="diagnostics-title">Каналы без данных</span>
            <span className="diagnostics-count">{empty.length}</span>
          </div>
          <p className="diagnostics-note">
            Значений нет — канал не опрашивается или не передан в телеметрию.
          </p>
          <ul className="diagnostics-list muted-list">
            {empty.map((item) => (
              <li key={item.column}>
                <span className="static-name">{item.name}</span>
                <span>нет данных</span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

// Колонки таблицы параметров
const TABLE_COLUMNS = [
  { key: "name", label: "Параметр", sortable: true },
  { key: "category", label: "Категория", sortable: true },
  { key: "current", label: "Текущее", sortable: true, align: "right" },
  { key: "norm", label: "Норма режима", sortable: false, align: "right" },
  {
    key: "risk",
    label: "Коэффициент отклонения",
    sortable: true,
    align: "right",
  },
  { key: "change", label: "Δ за окно", sortable: true, align: "right" },
  { key: "trend", label: "Тренд", sortable: false },
  { key: "level", label: "Группа", sortable: false, align: "center" },
];

/** ParameterTable — таблица параметров с сортировкой и переходом к деталям. */
function ParameterTable({
  parameters,
  sortKey,
  sortDirection,
  onSort,
  onSelect,
}) {
  if (!parameters || parameters.length === 0) {
    return (
      <EmptyState text="Параметры не найдены — измените условия фильтрации" />
    );
  }
  return (
    <div className="table-scroll">
      <table>
        <thead>
          <tr>
            {TABLE_COLUMNS.map((column) => (
              <th
                key={column.key}
                style={column.align ? { textAlign: column.align } : undefined}
              >
                {column.sortable ? (
                  <button
                    type="button"
                    className="th-sort"
                    onClick={() => onSort(column.key)}
                  >
                    {column.label}
                    <span className="sort-arrow">
                      <Icon
                        name={
                          sortKey === column.key && sortDirection === "asc"
                            ? "arrowUp"
                            : "down"
                        }
                        size={12}
                      />
                    </span>
                  </button>
                ) : (
                  column.label
                )}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {parameters.map((param) => (
            <tr
              key={param.column}
              tabIndex={0}
              className={
                param.riskLevel === "A"
                  ? "critical-row clickable-row"
                  : "clickable-row"
              }
              onClick={() => onSelect(param.name)}
              onKeyDown={(event) => {
                if (event.key === "Enter") onSelect(param.name);
              }}
              title="Открыть детали параметра"
            >
              <td>
                <span className="parameter-cell">
                  {param.name}
                  <span>
                    {param.type === "state"
                      ? "Состояние механизма"
                      : param.column}
                  </span>
                </span>
              </td>
              <td>{param.categoryLabel}</td>
              <td className="numeric">
                {param.type === "numeric"
                  ? formatValue(param.current, 2)
                  : param.currentLabel || "--"}
                {param.unit ? <span className="unit">{param.unit}</span> : null}
              </td>
              <td className="numeric">
                {param.type === "numeric" ? normLabel(param) : "—"}
              </td>
              <td className="numeric">{formatRatio(param.riskScore)}</td>
              <td className={`numeric ${trendClass(param.trendDirection)}`}>
                {formatPercent(param.changePct)}
              </td>
              <td className={`trend ${trendClass(param.trendDirection)}`}>
                {param.trend}
              </td>
              <td style={{ textAlign: "center" }}>
                <Badge
                  level={param.riskLevel}
                  suppressed={param.alarmSuppressed}
                />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** AsOfFilter — момент, на который показывается состояние (по умолчанию — конец файла данных). */
function AsOfFilter({ value, effective, range, onChange }) {
  const [draft, setDraft] = useState(value || toInputValue(effective));
  const pending = useRef(null);
  const editing = useRef(false);
  useEffect(() => {
    if (!editing.current) setDraft(value || toInputValue(effective));
  }, [value, effective]);
  useEffect(() => () => window.clearTimeout(pending.current), []);
  const commit = (input) => {
    window.clearTimeout(pending.current);
    if (input.value && input.validity.valid && input.value !== value)
      onChange(input.value);
  };
  const move = (delta) => {
    window.clearTimeout(pending.current);
    const date = new Date(draft || effective);
    if (!Number.isFinite(date.getTime())) return;
    date.setHours(date.getHours() + delta);
    const local = new Date(date.getTime() - date.getTimezoneOffset() * 60000)
      .toISOString()
      .slice(0, 16);
    if (
      (range?.minAsOf && local < toInputValue(range.minAsOf)) ||
      (range?.start && local < toInputValue(range.start)) ||
      (range?.end && local > toInputValue(range.end))
    )
      return;
    setDraft(local);
    onChange(local);
  };
  return (
    <div className="asof-filter">
      <label>
        <span>Момент оценки</span>
        <span className="date-input-wrap">
          <Icon name="calendar" size={15} />
          <input
            aria-label="Дата и время оценки"
            type="datetime-local"
            step="3600"
            value={draft}
            min={toInputValue(range?.minAsOf || range?.start)}
            max={toInputValue(range?.end)}
            onFocus={() => { editing.current = true; }}
            onChange={(event) => {
              const input = event.currentTarget;
              setDraft(input.value);
              window.clearTimeout(pending.current);
              if (input.value && input.validity.valid) {
                const selected = input.value;
                pending.current = window.setTimeout(
                  () => onChange(selected),
                  500,
                );
              }
            }}
            onBlur={(event) => {
              editing.current = false;
              commit(event.currentTarget);
            }}
            onKeyDown={(event) => {
              if (event.key === "Enter") {
                event.preventDefault();
                commit(event.currentTarget);
              }
            }}
          />
        </span>
      </label>
      <div className="hour-step">
        <button
          type="button"
          title="На час раньше"
          aria-label="На час раньше"
          disabled={!draft && !effective}
          onClick={() => move(-1)}
        >
          <Icon name="back" size={15} />
        </button>
        <button
          type="button"
          title="На час позже"
          aria-label="На час позже"
          disabled={!draft && !effective}
          onClick={() => move(1)}
        >
          <Icon name="chevron" size={15} />
        </button>
      </div>
      <button
        className={`latest-button ${!value ? "active" : ""}`}
        type="button"
        onClick={() => {
          window.clearTimeout(pending.current);
          setDraft(toInputValue(range?.end || effective));
          onChange("");
        }}
      >
        <span className="live-dot" />
        Последние данные
      </button>
    </div>
  );
}

/** ParameterModal — оценка параметра, график с нормой режима, рекомендация. */
function ParameterModal({
  parameterName,
  detail,
  loading,
  error,
  onClose,
  onRetry,
  tppId,
  boilerId,
  onReviewSaved,
  thresholds,
}) {
  const modalRef = useRef(null);
  useEffect(() => {
    const previous = document.activeElement;
    const overflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    modalRef.current?.querySelector("button")?.focus({ preventScroll: true });
    const handleKey = (event) => {
      if (event.key === "Escape") onClose();
      if (event.key === "Tab") {
        const items = [
          ...(modalRef.current?.querySelectorAll(
            'button:not(:disabled),a[href],input:not(:disabled),select:not(:disabled),textarea:not(:disabled),[tabindex="0"]',
          ) || []),
        ].filter((item) => item.getClientRects().length);
        const first = items[0],
          last = items[items.length - 1];
        if (event.shiftKey && document.activeElement === first) {
          event.preventDefault();
          last?.focus();
        } else if (!event.shiftKey && document.activeElement === last) {
          event.preventDefault();
          first?.focus();
        }
      }
    };
    window.addEventListener("keydown", handleKey);
    return () => {
      window.removeEventListener("keydown", handleKey);
      document.body.style.overflow = overflow;
      if (previous?.isConnected) previous.focus({ preventScroll: true });
    };
  }, [onClose]);

  const isNumeric = detail?.type === "numeric";
  const model = detail?.model || null;
  const distribution = detail?.distribution
    ? Object.entries(detail.distribution).map(([label, count]) => ({
        label,
        count,
      }))
    : [];

  return (
    <div className="modal-overlay" role="presentation" onClick={onClose}>
      <div
        className="modal-content wide"
        ref={modalRef}
        role="dialog"
        aria-modal="true"
        aria-label={parameterName}
        onClick={(event) => event.stopPropagation()}
      >
        <div className="modal-header">
          <div>
            <h2>{detail?.name || parameterName}</h2>
            {detail && (
              <p className="modal-subtitle">
                {detail.categoryLabel}
                {detail.unit ? ` • ${detail.unit}` : ""} •{" "}
                {detail.type === "numeric"
                  ? "числовой параметр"
                  : detail.type === "state"
                    ? "состояние механизма"
                    : "текстовое состояние"}
              </p>
            )}
          </div>
          <button
            type="button"
            className="modal-close"
            onClick={onClose}
            aria-label="Закрыть"
          >
            <Icon name="close" />
          </button>
        </div>

        <div className="modal-body">
          {loading && <LoadingSpinner text="Загрузка параметра..." />}

          {!loading && error && (
            <ErrorMessage message={error} onRetry={onRetry} />
          )}

          {!loading && !error && detail && (
            <>
              <div className="modal-badges">
                <Badge
                  level={detail.riskLevel}
                  suppressed={detail.alarmSuppressed}
                />
                <span className="modal-risk-name">
                  {detail.alarmSuppressed
                    ? "Индивидуальная тревога скрыта по решению эксперта"
                    : `Уровень: ${riskOf(detail.riskLevel).name}`}
                </span>
                {isNum(detail.riskScore) && (
                  <span className="modal-risk-score">
                    отклонение {formatRatio(detail.riskScore)} от обычного
                  </span>
                )}
                {model?.roleLabel && (
                  <span className="tag">{model.roleLabel}</span>
                )}
                {model?.mainInAlarm && !detail.alarmSuppressed && (
                  <span className="tag warn">главный параметр тревоги</span>
                )}
                {detail.frozen && !detail.alarmSuppressed && (
                  <span className="tag warn">
                    без изменения {detail.frozenHours} ч
                  </span>
                )}
                {detail.unusual && !detail.alarmSuppressed && (
                  <span className="tag warn">не в обычном состоянии</span>
                )}
              </div>

              {model?.evaluated && (
                <div
                  className="anomaly-scale"
                  aria-label="Шкала уровня отклонения"
                >
                  <strong>Коэффициент отклонения</strong>
                  {["G", "V", "B", "A"].map((level) => (
                    <span
                      key={level}
                      className={`scale-level risk-${level.toLowerCase()}`}
                    >
                      {riskOf(level).label} · {levelRange(level, thresholds)}
                    </span>
                  ))}
                </div>
              )}

              {isNumeric ? (
                <div className="modal-stats">
                  <div className="stat-item">
                    <span className="stat-label">Текущее</span>
                    <span className="stat-value">
                      {formatValue(detail.current, 2)}
                    </span>
                  </div>
                  <div className="stat-item">
                    <span className="stat-label">Ожидаемое для режима</span>
                    <span className="stat-value">
                      {formatValue(model?.expected, 2)}
                    </span>
                  </div>
                  <div className="stat-item">
                    <span className="stat-label">Норма режима</span>
                    <span className="stat-value">
                      {detail.norm?.label || "—"}
                    </span>
                  </div>
                  <div className="stat-item">
                    <span className="stat-label">От ожидания</span>
                    <span
                      className={`stat-value ${Number(model?.deviation) < 0 ? "trend-down" : "trend-up"}`}
                    >
                      {formatSigned(model?.deviation, 2)}
                    </span>
                  </div>
                  <div className="stat-item">
                    <span className="stat-label">Вклад в отклонение котла</span>
                    <span className="stat-value">
                      {isNum(model?.contributionPct)
                        ? `${formatValue(model.contributionPct, 1)}%`
                        : "—"}
                    </span>
                  </div>
                  <div className="stat-item">
                    <span className="stat-label">Изменение за окно</span>
                    <span
                      className={`stat-value ${trendClass(detail.trendDirection)}`}
                    >
                      {formatPercent(detail.changePct)}
                    </span>
                  </div>
                  <div className="stat-item">
                    <span className="stat-label">Минимум за окно</span>
                    <span className="stat-value">
                      {formatValue(detail.min, 2)}
                    </span>
                  </div>
                  <div className="stat-item">
                    <span className="stat-label">Максимум за окно</span>
                    <span className="stat-value">
                      {formatValue(detail.max, 2)}
                    </span>
                  </div>
                </div>
              ) : (
                <div className="modal-stats">
                  <div className="stat-item">
                    <span className="stat-label">Текущее</span>
                    <span className="stat-value">
                      {detail.currentLabel || "--"}
                    </span>
                  </div>
                  <div className="stat-item">
                    <span className="stat-label">Обычное состояние</span>
                    <span className="stat-value">
                      {detail.usualState || "—"}
                    </span>
                  </div>
                </div>
              )}

              {detail.riskReasons && detail.riskReasons.length > 0 && (
                <div className="modal-block">
                  <h3>Оценка</h3>
                  <ul className="reason-list">
                    {detail.riskReasons.map((reason, index) => (
                      <li key={index}>{reason}</li>
                    ))}
                  </ul>
                </div>
              )}

              {detail.equipment?.length > 0 && (
                <div className="modal-block equipment">
                  <h3>Связанное оборудование</h3>
                  <p>
                    {detail.equipment
                      .map((eq) => eq.name + (eq.code ? ` (${eq.code})` : ""))
                      .join(", ")}
                  </p>
                </div>
              )}

              <ExpertReview
                key={`${detail.column}:${detail.asOf}`}
                detail={detail}
                tppId={tppId}
                boilerId={boilerId}
                onSaved={onReviewSaved}
              />
              <div className="modal-block recommendation">
                <h3>
                  {detail.expertReview
                    ? "Исходная рекомендация модели"
                    : "Рекомендация"}
                </h3>
                <p>
                  {detail.recommendation ||
                    "Проверить оборудование, связанное с параметром."}
                </p>
              </div>

              {isNumeric && (
                <div className="modal-chart">
                  <h3>
                    Динамика за {detail.windowHours ?? "--"} ч: значение и норма
                    режима
                  </h3>
                  <MiniChart timeline={detail.timeline} unit={detail.unit} />
                </div>
              )}

              {!isNumeric && distribution.length > 0 && (
                <div className="modal-block">
                  <h3>Распределение значений за окно</h3>
                  <div className="distribution-list">
                    {distribution.map((item) => {
                      const total = distribution.reduce(
                        (sum, entry) => sum + entry.count,
                        0,
                      );
                      const percent = total
                        ? Math.round((item.count / total) * 100)
                        : 0;
                      return (
                        <div key={item.label} className="distribution-row">
                          <span className="distribution-label">
                            {item.label}
                          </span>
                          <span className="bar-track">
                            <span
                              className="bar-fill bar-g"
                              style={{ width: `${percent}%` }}
                            />
                          </span>
                          <span className="distribution-value">
                            {item.count} ч • {percent}%
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              <div className="modal-meta">
                <span>
                  Канал источника: <code>{detail.column}</code>
                </span>
                <span>
                  Часов с данными: <strong>{detail.count ?? "--"}</strong>
                </span>
                <span>
                  Момент оценки: <strong>{formatDateTime(detail.asOf)}</strong>
                </span>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
// Fleet progress updates do not change the selected boiler's sensor data.
// Reuse these trees while their actual inputs remain unchanged.
const MemoSensorCard = React.memo(SensorCard);
const MemoParameterTable = React.memo(ParameterTable);

export default function App() {
  const urlParams = useMemo(
    () =>
      typeof window !== "undefined"
        ? new URLSearchParams(window.location.search)
        : new URLSearchParams(),
    [],
  );

  const [dashboard, setDashboard] = useState(null);
  const [fleet, setFleet] = useState(null);
  const [fleetLoading, setFleetLoading] = useState(true);
  const [fleetError, setFleetError] = useState(null);
  const [tpps, setTpps] = useState([]);
  const [availableKas, setAvailableKas] = useState([]);
  const [sourceRanges, setSourceRanges] = useState({});
  const [selectedTpp, setSelectedTpp] = useState(
    () => urlParams.get("tpp") || "",
  );
  const [selectedKa, setSelectedKa] = useState(() => urlParams.get("ka") || "");
  // Момент, на который показывается состояние ('' — конец файла)
  const [asOf, setAsOf] = useState(() => urlParams.get("at") || "");
  const [selectionLoading, setSelectionLoading] = useState(true);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState(null);
  const [theme, setTheme] = useState(() => {
    if (typeof window === "undefined") return "dark";
    const saved = window.localStorage.getItem("dashboard-theme");
    if (saved === "light" || saved === "dark") return saved;
    return "dark";
  });
  const [activeTab, setActiveTab] = useState(() => {
    const tab = urlParams.get("tab");
    if (["fleet", "overview", "parameters", "alerts"].includes(tab)) return tab;
    return "overview";
  });

  const [search, setSearch] = useState(() => urlParams.get("search") || "");
  const [categoryFilter, setCategoryFilter] = useState(
    () => urlParams.get("category") || "all",
  );
  const [trendFilter, setTrendFilter] = useState(() =>
    ["increasing", "decreasing", "stable"].includes(urlParams.get("trend"))
      ? urlParams.get("trend")
      : "all",
  );
  const [riskFilter, setRiskFilter] = useState(
    () => urlParams.get("risk") || "all",
  );
  const [sortKey, setSortKey] = useState("risk");
  const [sortDirection, setSortDirection] = useState("desc");
  const [parameterView, setParameterView] = useState("table");

  const [alertFilter, setAlertFilter] = useState("all");

  const [selectedName, setSelectedName] = useState(null);
  const [detail, setDetail] = useState(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState(null);

  const detailRequestRef = useRef(0);
  const dashboardRequestRef = useRef(0);
  const fleetRequestRef = useRef(0);
  const fleetAbortRef = useRef(null);
  const fleetRef = useRef(null);
  const dashboardCacheRef = useRef(new Map());
  const dashboardAbortRef = useRef(null);
  const [calculationProgress, setCalculationProgress] = useState(null);
  const [calculationClientId] = useState(
    () =>
      globalThis.crypto?.randomUUID?.() ||
      `${Date.now()}-${Math.random().toString(36).slice(2)}`,
  );

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    window.localStorage.setItem("dashboard-theme", theme);
  }, [theme]);

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const values = {
      tpp: selectedTpp,
      ka: selectedKa,
      tab: activeTab,
      search,
      category: categoryFilter,
      risk: riskFilter,
      trend: trendFilter,
    };
    for (const [name, value] of Object.entries(values)) {
      if (value && value !== "all") params.set(name, value);
      else params.delete(name);
    }
    window.history.replaceState(
      null,
      "",
      `${window.location.pathname}?${params}`,
    );
  }, [
    selectedTpp,
    selectedKa,
    activeTab,
    search,
    categoryFilter,
    riskFilter,
    trendFilter,
  ]);

  const fetchDashboardPayload = useCallback(
    async (
      tppId,
      kaId,
      { force = false, signal, onProgress, focusSequence = 0 } = {},
    ) => {
      const query = new URLSearchParams({
        tpp_id: tppId,
        ka_id: kaId,
        progressive: "true",
        client_id: calculationClientId,
        focus_seq: String(focusSequence),
      });
      if (asOf) query.set("at", asOf);
      if (force) query.set("refresh", "true");
      const payload = await fetchCalculation(
        `${API_BASE}/api/dashboard?${query}`,
        {
          base: API_BASE,
          signal,
          onProgress,
          errorMessage: apiError,
        },
      );
      const key = dashboardCacheKey(tppId, kaId, asOf);
      const entry = { payload, cachedAt: Date.now() };
      dashboardCacheRef.current.delete(key);
      dashboardCacheRef.current.set(key, entry);
      while (dashboardCacheRef.current.size > 48)
        dashboardCacheRef.current.delete(
          dashboardCacheRef.current.keys().next().value,
        );
      return entry;
    },
    [asOf, calculationClientId],
  );

  const prepareDashboardSelection = useCallback(
    (tppId, kaId) => {
      dashboardRequestRef.current += 1;
      const cached = dashboardCacheRef.current.get(
        dashboardCacheKey(tppId, kaId, asOf),
      );
      if (cached) {
        setDashboard(cached.payload);
        setLoading(false);
      } else {
        setDashboard(null);
        setLoading(true);
      }
      setError(null);
      setSelectedName(null);
      setDetail(null);
    },
    [asOf],
  );

  const fleetId = dashboard?.calculation?.fleetId;
  const loadFleet = useCallback(
    async ({ force = false } = {}) => {
      if (!selectedTpp || !selectedKa) return;
      const requestId = ++fleetRequestRef.current;
      fleetAbortRef.current?.abort();
      const controller = new AbortController();
      fleetAbortRef.current = controller;
      setFleetLoading(true);
      setFleetError(null);
      try {
        let runId = force ? null : fleetId;
        for (;;) {
          const query = new URLSearchParams({
            progressive: "true",
            tpp_id: selectedTpp,
            ka_id: selectedKa,
          });
          if (asOf) query.set("at", asOf);
          if (runId) query.set("run_id", runId);
          if (force && !runId) query.set("refresh", "true");
          const response = await authFetch(
            `${API_BASE}/api/fleet-overview?${query}`,
            {
              cache: "no-store",
              signal: controller.signal,
            },
          );
          if (!response.ok) throw new Error(await apiError(response));
          const payload = await response.json();
          if (requestId !== fleetRequestRef.current) return;
          fleetRef.current = payload;
          setFleet(payload);
          const progress = payload.calculation;
          if (!progress || progress.complete) break;
          runId = progress.id;
          await waitForCalculation(
            Math.max(500, Math.min(5000, progress.pollAfterMs || 1500)),
            controller.signal,
          );
        }
      } catch (err) {
        if (err?.name !== "AbortError" && requestId === fleetRequestRef.current)
          setFleetError(
            err?.message || "Не удалось загрузить сводку по станциям",
          );
      } finally {
        if (requestId === fleetRequestRef.current) {
          fleetAbortRef.current = null;
          setFleetLoading(false);
        }
      }
    },
    [asOf, selectedTpp, selectedKa, fleetId],
  );

  useEffect(() => {
    // Only the selected boiler is requested first. Fleet polls read snapshots;
    // they never launch a browser-side storm of full dashboard requests.
    if (
      (!dashboard && !error) ||
      !selectedTpp ||
      !selectedKa ||
      selectionLoading
    )
      return;
    void loadFleet();
    return () => {
      fleetRequestRef.current += 1;
      fleetAbortRef.current?.abort();
    };
  }, [loadFleet, dashboard, error, selectedTpp, selectedKa, selectionLoading]);

  // --------------------------------------------------------------------------
  // Общий фильтр: ТЭЦ → доступные котлоагрегаты
  // --------------------------------------------------------------------------
  useEffect(() => {
    let cancelled = false;
    const loadTpps = async () => {
      try {
        const response = await authFetch(`${API_BASE}/api/tpps`, {
          cache: "no-store",
        });
        if (!response.ok) throw new Error(await apiError(response));
        const payload = await response.json();
        const list = Array.isArray(payload.tpps) ? payload.tpps : [];
        if (cancelled) return;
        setTpps(list);
        setSelectedTpp((current) =>
          list.some((tpp) => tpp.id === current) ? current : list[0]?.id || "",
        );
      } catch (err) {
        if (!cancelled) {
          setError(err?.message || "Не удалось загрузить список ТЭЦ");
          setSelectionLoading(false);
        }
      }
    };
    loadTpps();
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (!selectedTpp) return undefined;
    let cancelled = false;
    setSelectionLoading(true);
    const loadKas = async () => {
      try {
        const response = await authFetch(
          `${API_BASE}/api/tpps/${encodeURIComponent(selectedTpp)}/kas`,
          {
            cache: "no-store",
          },
        );
        if (!response.ok) throw new Error(await apiError(response));
        const payload = await response.json();
        const list = Array.isArray(payload.kas) ? payload.kas : [];
        if (cancelled) return;
        setAvailableKas(list);
        setSelectedKa((current) =>
          list.some((ka) => ka.id === current) ? current : list[0]?.id || "",
        );
        setError(null);
      } catch (err) {
        if (!cancelled)
          setError(
            err?.message || "Не удалось загрузить список котлоагрегатов",
          );
      } finally {
        if (!cancelled) setSelectionLoading(false);
      }
    };
    loadKas();
    return () => {
      cancelled = true;
    };
  }, [selectedTpp]);

  // --------------------------------------------------------------------------
  // Загрузка данных дашборда
  // --------------------------------------------------------------------------
  useEffect(() => {
    if (!selectedTpp || !selectedKa) return undefined;
    const controller = new AbortController();
    const scope = `${selectedTpp}:${selectedKa}`;
    const query = new URLSearchParams({ tpp_id: selectedTpp, ka_id: selectedKa });
    authFetch(`${API_BASE}/api/data-range?${query}`, {
      cache: "no-store", signal: controller.signal,
    })
      .then(async (response) => {
        if (!response.ok) return null;
        return response.json();
      })
      .then((result) => {
        if (!controller.signal.aborted && result?.dataRange)
          setSourceRanges((previous) => ({ ...previous, [scope]: result.dataRange }));
      })
      .catch(() => {}); // Manual date entry remains available if metadata cannot be read.
    return () => controller.abort();
  }, [selectedTpp, selectedKa]);

  const loadDashboard = useCallback(
    async ({ silent = false, force = false } = {}) => {
      if (!selectedTpp || !selectedKa) return;
      const cached = dashboardCacheRef.current.get(
        dashboardCacheKey(selectedTpp, selectedKa, asOf),
      );
      if (cached) setDashboard(cached.payload);
      const requestId = ++dashboardRequestRef.current;
      dashboardAbortRef.current?.abort();
      const controller = new AbortController();
      dashboardAbortRef.current = controller;
      setCalculationProgress(null);
      setError(null);
      setRefreshing(Boolean(silent || force));
      setLoading(!cached && !silent);
      try {
        const entry = await fetchDashboardPayload(selectedTpp, selectedKa, {
          force,
          focusSequence: requestId,
          signal: controller.signal,
          onProgress: (progress) => {
            if (dashboardRequestRef.current === requestId) {
              setCalculationProgress(progress);
              if (cached) setRefreshing(true);
            }
          },
        });
        if (dashboardRequestRef.current === requestId) {
          setDashboard(entry.payload);
          setError(null);
        }
      } catch (err) {
        if (
          err?.name !== "AbortError" &&
          dashboardRequestRef.current === requestId
        )
          setError(err?.message || "Не удалось загрузить данные дашборда");
      } finally {
        if (dashboardRequestRef.current === requestId) {
          setLoading(false);
          setRefreshing(false);
          setCalculationProgress(null);
        }
      }
    },
    [selectedTpp, selectedKa, asOf, fetchDashboardPayload],
  );

  useEffect(() => {
    if (!selectionLoading && selectedTpp && selectedKa) void loadDashboard();
    return () => {
      dashboardRequestRef.current += 1;
      dashboardAbortRef.current?.abort();
    };
  }, [selectedTpp, selectedKa, selectionLoading, loadDashboard]);

  // --------------------------------------------------------------------------
  // Детали параметра
  // --------------------------------------------------------------------------
  const openParameter = useCallback(
    async (name) => {
      if (!name) return;
      setSelectedName(name);
      setDetail(null);
      setDetailError(null);
      setDetailLoading(true);
      const requestId = detailRequestRef.current + 1;
      detailRequestRef.current = requestId;
      try {
        const query = new URLSearchParams({
          tpp_id: selectedTpp,
          ka_id: selectedKa,
        });
        if (asOf) query.set("at", asOf);
        const response = await authFetch(
          `${API_BASE}/api/parameter/${encodeURIComponent(name)}?${query}`,
          {
            cache: "no-store",
          },
        );
        if (!response.ok) {
          throw new Error(
            response.status === 404
              ? `Параметр «${name}» не найден в данных`
              : `Сервер вернул код ${response.status}`,
          );
        }
        const payload = await response.json();
        if (detailRequestRef.current === requestId) {
          setDetail(payload);
        }
      } catch (err) {
        if (detailRequestRef.current === requestId) {
          setDetailError(
            err && err.message ? err.message : "Ошибка загрузки параметра",
          );
        }
      } finally {
        if (detailRequestRef.current === requestId) {
          setDetailLoading(false);
        }
      }
    },
    [selectedTpp, selectedKa, asOf],
  );

  const onReviewSaved = useCallback(
    async (review) => {
      setDetail((current) => {
        if (!current?.observations?.some((item) => item.f_id === review.f_id))
          return current;
        return {
          ...current,
          expertReview: review,
          alarmSuppressed: review.decision === "rejected",
          riskLevel:
            review.decision === "rejected"
              ? "N"
              : current.rawRiskLevel || current.riskLevel,
        };
      });
      dashboardCacheRef.current.clear();
      await loadDashboard({ silent: true, force: true });
    },
    [loadDashboard],
  );

  const closeModal = useCallback(() => {
    detailRequestRef.current += 1;
    setSelectedName(null);
    setDetail(null);
    setDetailError(null);
    setDetailLoading(false);
  }, []);

  // Смена момента: адрес страницы, перерасчёт открытого агрегата (старые данные видны до ответа)
  const asOfRef = useRef(asOf);
  useEffect(() => {
    if (asOfRef.current === asOf) return;
    asOfRef.current = asOf;
    const params = new URLSearchParams(window.location.search);
    if (asOf) params.set("at", asOf);
    else params.delete("at");
    const search = params.toString();
    window.history.replaceState(
      null,
      "",
      `${window.location.pathname}${search ? `?${search}` : ""}`,
    );
    closeModal();
    fleetRef.current = null;
    setFleet(null);
    setFleetLoading(true);
  }, [asOf, activeTab, loadDashboard, closeModal]);

  // Глубокая ссылка: /?param=<название параметра> сразу открывает карточку
  useEffect(() => {
    const initialParam = new URLSearchParams(window.location.search).get(
      "param",
    );
    if (initialParam) {
      openParameter(initialParam);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // --------------------------------------------------------------------------
  // Производные данные
  // --------------------------------------------------------------------------
  const overview = dashboard?.overview;
  const summary = dashboard?.summary;
  const dataRange = overview?.dataRange || sourceRanges[`${selectedTpp}:${selectedKa}`] || fleet?.dataRange;
  const effectiveAsOf =
    (activeTab === "fleet" ? fleet?.asOf : overview?.asOf) || asOf || dataRange?.end;
  const alerts = dashboard?.alerts || [];
  const equipment = overview?.equipmentName || "—";

  const allParameters = useMemo(
    () => Object.values(dashboard?.parameters || {}),
    [dashboard],
  );

  const riskCounts = useMemo(
    () =>
      allParameters.reduce(
        (counts, p) => {
          counts[p.riskLevel || "N"] = (counts[p.riskLevel || "N"] || 0) + 1;
          return counts;
        },
        { A: 0, B: 0, V: 0, G: 0, N: 0 },
      ),
    [allParameters],
  );

  const filteredParameters = useMemo(() => {
    const query = search.trim().toLowerCase();
    const riskWeight = { A: 4, B: 3, V: 2, G: 1 };

    const list = allParameters.filter((param) => {
      if (categoryFilter !== "all" && param.category !== categoryFilter)
        return false;
      if (
        trendFilter !== "all" &&
        (param.type !== "numeric" || param.trendDirection !== trendFilter)
      )
        return false;
      if (riskFilter !== "all" && param.riskLevel !== riskFilter) return false;
      if (query) {
        const haystack =
          `${param.name} ${param.categoryLabel} ${param.column}`.toLowerCase();
        if (!haystack.includes(query)) return false;
      }
      return true;
    });

    const sorted = [...list].sort((a, b) => {
      switch (sortKey) {
        case "name":
          return String(a.name).localeCompare(String(b.name), "ru");
        case "category":
          return String(a.categoryLabel || "").localeCompare(
            String(b.categoryLabel || ""),
            "ru",
          );
        case "current":
          return (Number(a.current) || 0) - (Number(b.current) || 0);
        case "change":
          return (
            Math.abs(Number(a.changePct) || 0) -
            Math.abs(Number(b.changePct) || 0)
          );
        case "risk":
        default: {
          const diff = (Number(a.riskScore) || 0) - (Number(b.riskScore) || 0);
          if (diff !== 0) return diff;
          return (
            (riskWeight[a.riskLevel] || 0) - (riskWeight[b.riskLevel] || 0)
          );
        }
      }
    });

    if (sortDirection === "desc") sorted.reverse();
    return sorted;
  }, [
    allParameters,
    search,
    categoryFilter,
    riskFilter,
    trendFilter,
    sortKey,
    sortDirection,
  ]);

  const handleSort = useCallback(
    (key) => {
      if (sortKey === key) {
        setSortDirection((direction) => (direction === "asc" ? "desc" : "asc"));
      } else {
        setSortKey(key);
        setSortDirection(key === "name" || key === "category" ? "asc" : "desc");
      }
    },
    [sortKey],
  );

  const showRisk = useCallback((level) => {
    setSearch("");
    setCategoryFilter("all");
    setTrendFilter("all");
    setRiskFilter(level);
    setActiveTab("parameters");
  }, []);

  const showCategory = useCallback((category) => {
    setSearch("");
    setRiskFilter("all");
    setTrendFilter("all");
    setCategoryFilter(category);
    setActiveTab("parameters");
  }, []);

  const resetFilters = useCallback(() => {
    setSearch("");
    setTrendFilter("all");
    setCategoryFilter("all");
    setRiskFilter("all");
  }, []);

  const showTrend = useCallback((direction) => {
    setSearch("");
    setCategoryFilter("all");
    setRiskFilter("all");
    setTrendFilter((previous) => (previous === direction ? "all" : direction));
    setActiveTab("parameters");
  }, []);

  const filtersActive =
    search !== "" ||
    categoryFilter !== "all" ||
    riskFilter !== "all" ||
    trendFilter !== "all";

  const unitScopeActive = activeTab !== "fleet";
  const busy = unitScopeActive
    ? refreshing || loading || selectionLoading
    : fleetLoading;
  const activeError = unitScopeActive ? error : fleetError;
  const levelThresholds = overview?.model?.levelThresholds;
  const chosenUnit = availableKas.find((item) => item.id === selectedKa);
  const currentStation = tpps.find((item) => item.id === selectedTpp);
  const chooseStation = (tppId) => {
    if (tppId === selectedTpp) {
      if (activeTab === "fleet") setActiveTab("overview");
      return;
    }
    closeModal();
    resetFilters();
    setSelectedTpp(tppId);
    setAvailableKas([]);
    setSelectedKa("");
    setSelectionLoading(true);
    prepareDashboardSelection(tppId, "");
    setActiveTab("overview");
  };
  const chooseUnit = (kaId) => {
    closeModal();
    resetFilters();
    setSelectedKa(kaId);
    prepareDashboardSelection(selectedTpp, kaId);
    setActiveTab("overview");
  };
  const openFleetUnit = (tppId, kaId) => {
    closeModal();
    resetFilters();
    setSelectedTpp(tppId);
    setSelectedKa(kaId);
    const station = fleetRef.current?.stations?.find(
      (item) => item.id === tppId,
    );
    if (station?.units?.length) setAvailableKas(station.units);
    prepareDashboardSelection(tppId, kaId);
    setActiveTab("overview");
  };
  const cards = availableKas.map((unit) => {
    const normalizeMoment = (value) =>
      String(value || "")
        .replace(" ", "T")
        .slice(0, 16);
    const sameMoment =
      !fleet ||
      !("requestedAt" in fleet) ||
      normalizeMoment(fleet.requestedAt) === normalizeMoment(asOf);
    const fleetUnit =
      sameMoment &&
      fleet?.stations
        ?.find((s) => s.id === selectedTpp)
        ?.units?.find((u) => u.id === unit.id);
    const source = fleetUnit || unit;
    const snapshot = (source.lastUpdate || fleet?.asOf || "").slice(0, 16);
    const matchesTime =
      snapshot && snapshot === String(effectiveAsOf || "").slice(0, 16);
    const known =
      matchesTime || source.calculationStatus
        ? source
        : {
            id: unit.id,
            name: unit.name,
            description: unit.description,
            calculationStatus: "queued",
          };
    if (unit.id !== selectedKa) return known;
    if (!dashboard)
      return {
        ...known,
        calculationStatus:
          calculationProgress?.status ||
          (loading ? "running" : known.calculationStatus),
      };
    return {
      ...known,
      ...overview,
      id: unit.id,
      name: unit.name,
      description: unit.description,
      steamOutputTph:
        overview && "steamOutputTph" in overview
          ? overview.steamOutputTph
          : known.steamOutputTph,
      healthScore: summary?.healthScore,
    };
  });
  const unitTabs = [
    { id: "overview", label: "Обзор" },
    { id: "parameters", label: "Параметры", count: allParameters.length },
    { id: "alerts", label: "Предупреждения", count: alerts.length },
  ];

  return (
    <main className="app-shell">
      <header className="app-topbar">
        <a
          className="app-brand"
          href="/"
          onClick={(event) => {
            event.preventDefault();
            setActiveTab("fleet");
          }}
        >
          <span>
            <strong>Цифровой двойник</strong>
          </span>
        </a>
        <nav className="scope-tabs" aria-label="Область мониторинга">
          <button
            type="button"
            className={!unitScopeActive ? "active" : ""}
            onClick={() => setActiveTab("fleet")}
          >
            Все станции
          </button>
          <button
            type="button"
            className={unitScopeActive ? "active" : ""}
            onClick={() => setActiveTab("overview")}
          >
            Детализация
          </button>
        </nav>
        <div className="topbar-meta">
          <span className="update-meta">
            <i className={activeError ? "failed" : busy ? "pending" : ""} />
            {activeError
              ? "Нет связи с сервером"
              : busy
                ? "Обновление данных"
                : "Данные получены"}
          </span>
          <button
            className="icon-button theme-toggle"
            type="button"
            title={
              theme === "dark"
                ? "Включить светлую тему"
                : "Включить тёмную тему"
            }
            aria-label={
              theme === "dark"
                ? "Включить светлую тему"
                : "Включить тёмную тему"
            }
            onClick={() =>
              setTheme((previous) => (previous === "dark" ? "light" : "dark"))
            }
          >
            <Icon name={theme === "dark" ? "sun" : "moon"} />
          </button>
          {OTHER_DASHBOARD.url !== "#" && (
            <a
              className="icon-button"
              href={OTHER_DASHBOARD.url}
              target="_blank"
              rel="noreferrer"
              aria-label={OTHER_DASHBOARD.label}
            >
              <Icon name="external" />
            </a>
          )}
        </div>
      </header>
      <div className="workspace">
        <div className="control-bar">
          <AsOfFilter
            value={asOf}
            effective={effectiveAsOf}
            range={dataRange}
            onChange={setAsOf}
          />
          <button
            type="button"
            className="action-button refresh-button"
            onClick={() =>
              unitScopeActive
                ? loadDashboard({ silent: true, force: true })
                : loadFleet({ force: true })
            }
            disabled={
              unitScopeActive ? refreshing || !selectedKa : fleetLoading
            }
          >
            <Icon name="refresh" size={15} />
            {refreshing ? "Обновление…" : "Обновить"}
          </button>
          <span className="snapshot-label">
            <Icon name="clock" size={14} />
            {effectiveAsOf ? formatDateTime(effectiveAsOf) : "Момент не выбран"}
          </span>
        </div>
        {unitScopeActive && (
          <StationTabs
            stations={tpps}
            selected={selectedTpp}
            onSelect={chooseStation}
            loading={selectionLoading}
          />
        )}
        {unitScopeActive && (
          <BoilerStrip
            units={cards}
            selected={unitScopeActive ? selectedKa : null}
            onSelect={chooseUnit}
            loading={selectionLoading}
          />
        )}

        {activeTab === "fleet" ? (
          <>
            <div className="page-heading">
              <div>
                <h1>Состояние станций</h1>
              </div>
              <span className="muted">
                {fleet?.summary?.stationsTotal ?? tpps.length} станций ·{" "}
                {fleet?.summary?.unitsTotal ?? "—"} котлоагрегатов
              </span>
            </div>
            <FleetOverview
              data={fleet}
              loading={fleetLoading}
              error={fleetError}
              onRetry={loadFleet}
              onOpenUnit={openFleetUnit}
              formatValue={formatValue}
              stations={tpps}
            />
          </>
        ) : (
          <>
            <div className="page-heading">
              <div>
                <p className="breadcrumb">
                  {currentStation?.name || overview?.tppName || "Станция"}
                  <span>/</span>
                  {chosenUnit?.description || "Котельное оборудование"}
                </p>
                <h1>Котлоагрегат {chosenUnit?.name || equipment}</h1>
              </div>
              <ModelAccuracy
                value={overview?.modelAccuracy ?? chosenUnit?.modelAccuracy}
                metric={
                  overview?.modelAccuracyMetric ||
                  chosenUnit?.modelAccuracyMetric ||
                  "precision"
                }
              />
            </div>
            {error && (
              <div className="inline-error">
                <Icon name="warning" />
                {error}
                {dashboard ? " · Показаны последние полученные данные" : ""}
                <button
                  type="button"
                  onClick={() => loadDashboard({ silent: true, force: true })}
                >
                  Повторить
                </button>
              </div>
            )}
            {loading && !dashboard ? (
              <DashboardSkeleton
                tab={activeTab}
                status={calculationProgress?.status}
              />
            ) : !dashboard ? (
              <EmptyState text="Выберите доступный котлоагрегат" />
            ) : (
              <div
                className={`unit-results ${refreshing || loading ? "is-refreshing" : ""}`}
                aria-busy={refreshing || loading}
              >
                {(refreshing || loading) && (
                  <div className="calculation-notice" role="status">
                    <span className="inline-loader" />
                    Обновление расчёта выбранного котла…
                  </div>
                )}
                <section
                  className="equipment-status-strip"
                  aria-label="Режим и техническое состояние агрегата"
                >
                  <div className="is-big">
                    <span>Состояние работы</span>
                    <strong>
                      <OperatingState data={overview} />
                    </strong>
                    {overview?.operatingStateSource !== "repairs" && (
                      <small>По телеметрии</small>
                    )}
                  </div>
                  <div className="is-big health-status">
                    <span>Коэффициент технического состояния</span>
                    <strong
                      className={`tone-${healthTone(summary?.healthScore)}`}
                    >
                      {isNum(summary?.healthScore)
                        ? formatValue(summary.healthScore, 0)
                        : "Нет оценки"}
                      {isNum(summary?.healthScore) && <small> / 100</small>}
                    </strong>
                    <span className="health-meter">
                      <i
                        style={{
                          width: `${Math.max(0, Math.min(100, Number(summary?.healthScore) || 0))}%`,
                        }}
                      />
                    </span>
                  </div>
                  <ClassifierRisk
                    data={
                      overview?.assessment ||
                      overview?.classifier ||
                      summary?.classifier
                    }
                  />
                  <div className="is-big worst-status">
                    <span>Наибольшее отклонение</span>
                    <button
                      type="button"
                      disabled={!summary?.worst}
                      onClick={() => openParameter(summary?.worst?.name)}
                    >
                      <strong
                        className="worst-sensor-name"
                        title={summary?.worst?.name}
                      >
                        {summary?.worst?.name || "Нет оценки"}
                      </strong>
                    </button>
                  </div>
                </section>
                {overview?.operatingStateWarning && (
                  <div className="inline-notice">
                    <Icon name="warning" />
                    {overview.operatingStateWarning}
                  </div>
                )}
                {overview?.storage && overview.storage.status !== "ok" && (
                  <div className="inline-notice">
                    Экспертные решения и запись в БД недоступны:{" "}
                    {overview.storage.reason}
                  </div>
                )}
                {summary?.suppressedCount > 0 && (
                  <div className="inline-notice">
                    Тревоги {summary.suppressedCount} датчиков опровергнуты
                    экспертами. Исходные коэффициенты сохранены.
                  </div>
                )}
                {dashboard?.cacheWarning && (
                  <div className="inline-notice">{dashboard.cacheWarning}</div>
                )}
                <nav
                  className="unit-tabs"
                  aria-label="Разделы выбранного котлоагрегата"
                >
                  {unitTabs.map((tab) => (
                    <button
                      type="button"
                      key={tab.id}
                      className={activeTab === tab.id ? "active" : ""}
                      onClick={() => setActiveTab(tab.id)}
                    >
                      {tab.label}
                      {tab.count !== undefined && <span>{tab.count}</span>}
                    </button>
                  ))}
                </nav>
                {summary?.statusCritical && (
                  <div className="alert-banner">
                    <Icon name="warning" />
                    <div>
                      <strong>
                        {overview?.technicalStatusLabel ||
                          "Критические отклонения"}
                      </strong>
                      <p>
                        Отклонения сохраняются не менее{" "}
                        {overview?.model?.persistHours ?? 3} ч. Проверьте
                        параметры и связанное оборудование.
                      </p>
                    </div>
                    <button
                      type="button"
                      onClick={() => setActiveTab("alerts")}
                    >
                      Перейти к предупреждениям
                      <Icon name="chevron" size={14} />
                    </button>
                  </div>
                )}

                {activeTab === "overview" && (
                  <div className="overview-content">
                    <div className="overview-primary">
                      <HistoryChart points={summary?.healthSeries || []} />
                      <AttentionPanel
                        parameters={allParameters}
                        onSelect={openParameter}
                        onOpenAlerts={() => setActiveTab("alerts")}
                        formatValue={formatValue}
                      />
                    </div>
                    <div className="analysis-grid">
                      <section className="panel categories-panel">
                        <PanelHeader
                          title="Категории и тренды"
                          subtitle="Выберите категорию или направление изменения"
                        />
                        <CategoryBlocks
                          categories={summary?.byCategory}
                          activeCategory={categoryFilter}
                          onSelect={showCategory}
                        />
                        <div className="trend-block">
                          <h3>
                            Изменение параметров за{" "}
                            {overview?.observationHours ?? "—"} ч
                          </h3>
                          <QuickTrends
                            counts={summary?.trendCounts}
                            selected={trendFilter}
                            onSelect={showTrend}
                          />
                        </div>
                      </section>
                      <section className="panel risk-panel">
                        <PanelHeader
                          title="Распределение отклонений"
                          subtitle="Выберите уровень для просмотра параметров"
                        />
                        <RiskBars
                          byRisk={riskCounts}
                          activeRisk={riskFilter}
                          onSelect={showRisk}
                          thresholds={levelThresholds}
                        />
                      </section>
                    </div>
                    <details className="panel expandable-panel">
                      <summary>
                        <span>Состояние механизмов</span>
                        <b>{summary?.states?.length || 0}</b>
                        <Icon name="down" size={15} />
                      </summary>
                      <StateCards
                        states={summary?.states}
                        onSelect={openParameter}
                      />
                    </details>
                    <details className="panel expandable-panel">
                      <summary>
                        <span>Диагностика каналов</span>
                        <b>
                          {(summary?.frozen?.length || 0) +
                            (summary?.unavailable?.length || 0) +
                            (summary?.missing?.length || 0)}
                        </b>
                        <Icon name="down" size={15} />
                      </summary>
                      <DiagnosticsPanels
                        frozen={summary?.frozen}
                        unavailable={summary?.unavailable}
                        missing={summary?.missing}
                        onSelect={openParameter}
                      />
                    </details>
                  </div>
                )}

                {activeTab === "parameters" && (
                  <section
                    className="panel parameters-panel"
                    aria-labelledby="params-title"
                  >
                    <PanelHeader
                      title={`Параметры ${equipment}`}
                      subtitle={`Показано ${filteredParameters.length} из ${allParameters.length}`}
                    >
                      <div
                        className="view-switch"
                        role="group"
                        aria-label="Вид параметров"
                      >
                        <button
                          type="button"
                          aria-label="Таблица"
                          title="Таблица"
                          className={
                            parameterView === "table" ? "is-active" : ""
                          }
                          onClick={() => setParameterView("table")}
                        >
                          <Icon name="table" size={17} />
                        </button>
                        <button
                          type="button"
                          aria-label="Карточки"
                          title="Карточки"
                          className={
                            parameterView === "cards" ? "is-active" : ""
                          }
                          onClick={() => setParameterView("cards")}
                        >
                          <Icon name="grid" size={17} />
                        </button>
                      </div>
                    </PanelHeader>
                    <div className="toolbar">
                      <label className="search-field">
                        <Icon name="search" size={17} />
                        <span className="sr-only">Поиск параметра</span>
                        <input
                          type="search"
                          aria-label="Поиск параметра"
                          placeholder="Найти параметр или канал…"
                          value={search}
                          onChange={(event) => setSearch(event.target.value)}
                        />
                      </label>
                      <label className="select-field">
                        <span>Категория</span>
                        <select
                          value={categoryFilter}
                          onChange={(event) =>
                            setCategoryFilter(event.target.value)
                          }
                        >
                          <option value="all">Все категории</option>
                          {(summary?.byCategory || []).map((category) => (
                            <option
                              key={category.category}
                              value={category.category}
                            >
                              {category.label} ({category.total})
                            </option>
                          ))}
                        </select>
                      </label>
                      <label className="select-field">
                        <span>Отклонение</span>
                        <select
                          value={riskFilter}
                          onChange={(event) =>
                            setRiskFilter(event.target.value)
                          }
                        >
                          <option value="all">Все уровни</option>
                          {RISK_LEVELS.map((level) => (
                            <option key={level} value={level}>
                              {riskOf(level).label} · {riskOf(level).name} (
                              {riskCounts[level] ?? 0})
                            </option>
                          ))}
                        </select>
                      </label>
                      <label className="select-field">
                        <span>Сортировка</span>
                        <select
                          value={`${sortKey}:${sortDirection}`}
                          onChange={(event) => {
                            const [key, direction] =
                              event.target.value.split(":");
                            setSortKey(key);
                            setSortDirection(direction);
                          }}
                        >
                          {SORT_OPTIONS.flatMap((option) => [
                            <option
                              key={`${option.value}:desc`}
                              value={`${option.value}:desc`}
                            >
                              {option.label} · по убыванию
                            </option>,
                            <option
                              key={`${option.value}:asc`}
                              value={`${option.value}:asc`}
                            >
                              {option.label} · по возрастанию
                            </option>,
                          ])}
                        </select>
                      </label>
                      {filtersActive && (
                        <button
                          type="button"
                          className="action-button"
                          onClick={resetFilters}
                        >
                          Сбросить
                        </button>
                      )}
                    </div>
                    <QuickTrends
                      counts={summary?.trendCounts}
                      selected={trendFilter}
                      onSelect={showTrend}
                    />
                    {parameterView === "cards" ? (
                      filteredParameters.length ? (
                        <div className="sensor-grid">
                          {filteredParameters.map((parameter) => (
                            <MemoSensorCard
                              key={parameter.column}
                              parameter={parameter}
                              onSelect={openParameter}
                            />
                          ))}
                        </div>
                      ) : (
                        <EmptyState text="По выбранным фильтрам параметры не найдены" />
                      )
                    ) : (
                      <MemoParameterTable
                        parameters={filteredParameters}
                        sortKey={sortKey}
                        sortDirection={sortDirection}
                        onSort={handleSort}
                        onSelect={openParameter}
                      />
                    )}
                  </section>
                )}

                {activeTab === "alerts" && (
                  <section className="panel alerts-section">
                    <PanelHeader
                      title="Предупреждения"
                      subtitle={`${alerts.length} активных предупреждений · ${equipment}`}
                    />
                    <AlertList
                      alerts={alerts}
                      onSelect={openParameter}
                      filter={alertFilter}
                      onFilterChange={setAlertFilter}
                    />
                    <RejectedParameters
                      parameters={allParameters}
                      onSelect={openParameter}
                    />
                  </section>
                )}
              </div>
            )}
          </>
        )}
        <footer className="dashboard-footer">
          <span>
            Цифровой двойник
            <span className="footer-divider" />
            {unitScopeActive
              ? overview?.dataSourceLabel || "Источник не получен"
              : fleet?.dataSourceLabel || "Источник не получен"}
          </span>
          <span>Момент оценки: {formatDateTime(effectiveAsOf)}</span>
        </footer>
      </div>
      {selectedName && (
        <ParameterModal
          parameterName={selectedName}
          detail={detail}
          loading={detailLoading}
          error={detailError}
          onClose={closeModal}
          onRetry={() => openParameter(selectedName)}
          tppId={selectedTpp}
          boilerId={selectedKa}
          onReviewSaved={onReviewSaved}
          thresholds={levelThresholds}
        />
      )}
    </main>
  );
}
