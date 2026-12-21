import {
  formatDateTime,
  formatRatio,
  formatValue,
  isNum,
} from "../dashboard/format.js";
import React, { useMemo } from "react";

export function MiniChart({ timeline, unit = "" }) {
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
