import React, { useEffect, useId, useMemo, useState } from "react";
import { PanelHeader } from "./PlantNavigation";
import { getApiUrl } from "../lib/api-url";
import { fetchCalculation } from "../lib/calculations";

const hasValue = (point) =>
  point?.value !== null &&
  point?.value !== undefined &&
  Number.isFinite(Number(point.value));
const emptyPoints = [];
const timeFormat = new Intl.DateTimeFormat("ru-RU", {
  day: "2-digit",
  month: "2-digit",
  hour: "2-digit",
  minute: "2-digit",
});

function HistoryChart({ points: saved = emptyPoints, historyPending, tppId, kaId, at, calculationId }) {
  const [hours, setHours] = useState(72);
  const [hover, setHover] = useState(null);
  const [history, setHistory] = useState(null);
  const id = useId().replace(/:/g, "");
  const key = tppId && kaId && at ? JSON.stringify([tppId, kaId, at, calculationId]) : null;
  const needsHistory = historyPending ?? (saved.length < 168 || saved.some((point) => !hasValue(point)));
  const result = needsHistory && history?.key === key ? history : null;
  useEffect(() => {
    if (!key || !needsHistory || result?.points) return;
    const controller = new AbortController();
    const base = getApiUrl();
    const query = new URLSearchParams({ tpp_id: tppId, ka_id: kaId, at });
    fetchCalculation(`${base}/api/health-series?${query}`, {
      base,
      signal: controller.signal,
      errorMessage: async (response) => {
        const body = await response.json().catch(() => ({}));
        return body.detail || "Не удалось рассчитать историю КТС";
      },
    })
      .then(({ healthSeries }) => {
        if (!controller.signal.aborted) setHistory({ key, points: healthSeries });
      })
      .catch((error) => {
        if (!controller.signal.aborted) setHistory({ key, error: error.message });
      });
    return () => controller.abort();
  }, [key, needsHistory, tppId, kaId, at, result?.points]);
  const points = useMemo(() => {
    if (!result?.points) return saved;
    const merged = new Map(saved.map((point) => [point.time, point]));
    for (const point of result.points) merged.set(point.time, point);
    return [...merged.values()].sort((a, b) => a.time.localeCompare(b.time));
  }, [saved, result]);
  const data = useMemo(() => {
    const end = points.length
      ? new Date(points[points.length - 1].time).getTime()
      : NaN;
    return points.filter(
      (p) => new Date(p.time).getTime() > end - hours * 3600000,
    );
  }, [points, hours]);
  const shorterHistory = points.length > 0 && data.length < hours;
  const W = 850,
    H = 210,
    pad = { left: 38, right: 16, top: 18, bottom: 30 };
  const firstTime = new Date(data[0]?.time).getTime();
  const timeSpan = new Date(data[data.length - 1]?.time).getTime() - firstTime;
  const x = (i) =>
    pad.left +
    (timeSpan
      ? (new Date(data[i].time).getTime() - firstTime) / timeSpan
      : 0.5) *
      (W - pad.left - pad.right);
  const y = (v) =>
    pad.top +
    ((100 - Math.max(0, Math.min(100, Number(v)))) / 100) *
      (H - pad.top - pad.bottom);
  const segments = [];
  data.forEach((point, index) => {
    if (!hasValue(point)) return;
    if (!index || !hasValue(data[index - 1])) segments.push([]);
    segments[segments.length - 1].push(index);
  });
  const line = (indices) =>
    indices
      .map(
        (i, j) =>
          `${j ? "L" : "M"}${x(i).toFixed(1)},${y(data[i].value).toFixed(1)}`,
      )
      .join(" ");
  const path = segments.map(line).join(" ");
  const area = segments
    .map(
      (indices) =>
        `${line(indices)} L${x(indices[indices.length - 1])},${y(0)} L${x(indices[0])},${y(0)}Z`,
    )
    .join(" ");
  const formatTime = (time) => timeFormat.format(new Date(time));
  const active = hover !== null ? data[hover] : null;
  return (
    <section className="panel history-panel">
      <PanelHeader
        title="Динамика технического состояния"
        subtitle="Коэффициент технического состояния, 0–100"
      >
        <div className="period-toggle" aria-label="Период графика">
          {[24, 72, 168].map((value) => (
            <button
              type="button"
              key={value}
              className={hours === value ? "active" : ""}
              aria-pressed={hours === value}
              onClick={() => {
                setHours(value);
                setHover(null);
              }}
            >
              {value === 168 ? "7 дней" : `${value} ч`}
            </button>
          ))}
        </div>
      </PanelHeader>
      {key && needsHistory && !result && (
        <p className="chart-caption" role="status">Загружаем историю КТС до выбранного часа…</p>
      )}
      {result?.error && <p className="chart-caption">{result.error}</p>}
      {shorterHistory && (
        <p className="chart-caption">
          Доступная история короче выбранного периода: показано {data.length} из {hours} часовых точек.
        </p>
      )}
      {!segments.length ? (
        <div className="chart-empty">
          За выбранный период нет оценок технического состояния
        </div>
      ) : (
        <div className="health-history">
          <svg
            viewBox={`0 0 ${W} ${H}`}
            role="img"
            aria-label={`Динамика коэффициента технического состояния за ${hours} ч`}
            onMouseLeave={() => setHover(null)}
          >
            <defs>
              <clipPath id={`history-clip-${id}`}>
                <rect
                  x={pad.left}
                  y={pad.top}
                  width={W - pad.left - pad.right}
                  height={H - pad.top - pad.bottom}
                />
              </clipPath>
            </defs>
            {[0, 25, 50, 75, 100].map((value) => (
              <g key={value}>
                <line
                  className={
                    value === 50 ? "history-threshold" : "history-grid"
                  }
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
                  {value}
                </text>
              </g>
            ))}
            <g clipPath={`url(#history-clip-${id})`}>
              <path className="history-area" d={area} />
              <path className="history-line" d={path} />
              {segments
                .filter((indices) => indices.length === 1)
                .map((indices) => (
                  <circle
                    key={indices[0]}
                    cx={x(indices[0])}
                    cy={y(data[indices[0]].value)}
                    r="3"
                    fill="var(--cyan)"
                  />
                ))}
            </g>
            {[
              0,
              Math.floor((data.length - 1) / 3),
              Math.floor(((data.length - 1) * 2) / 3),
              data.length - 1,
            ]
              .filter((v, i, a) => a.indexOf(v) === i)
              .map((idx, i, a) => (
                <text
                  key={idx}
                  className="chart-axis-label"
                  x={x(idx)}
                  y={H - 8}
                  textAnchor={
                    i === 0 ? "start" : i === a.length - 1 ? "end" : "middle"
                  }
                >
                  {formatTime(data[idx].time)}
                </text>
              ))}
            {data.map((p, i) => (
              <rect
                key={p.time}
                className="history-hit"
                x={
                  x(i) -
                  Math.max(2, (W - pad.left - pad.right) / data.length / 2)
                }
                y={pad.top}
                width={Math.max(4, (W - pad.left - pad.right) / data.length)}
                height={H - pad.top - pad.bottom}
                onMouseEnter={() => setHover(i)}
              >
                <title>
                  {formatTime(p.time)}:{" "}
                  {hasValue(p) ? `КТС ${p.value}` : "Нет оценки"}
                </title>
              </rect>
            ))}
            {active && hasValue(active) && (
              <g className="history-crosshair">
                <line
                  x1={x(hover)}
                  x2={x(hover)}
                  y1={pad.top}
                  y2={H - pad.bottom}
                />
                <circle cx={x(hover)} cy={y(active.value)} r="4" />
              </g>
            )}
          </svg>
          <div className="chart-legend">
            <span>
              <i className="legend-line" />
              Коэффициент технического состояния
            </span>
            <span>
              <i className="legend-line dashed" />
              Граница отклонения
            </span>
            {active && (
              <strong>
                {formatTime(active.time)} ·{" "}
                {hasValue(active) ? active.value : "Нет оценки"}
              </strong>
            )}
          </div>
        </div>
      )}
    </section>
  );
}

export default React.memo(HistoryChart);
