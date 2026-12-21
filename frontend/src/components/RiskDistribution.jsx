import React from "react";

const LEVELS = [
  ["A", "А", "Критические", "red"],
  ["B", "Б", "Высокие", "amber"],
  ["V", "В", "Значимые", "amber"],
  ["G", "Г", "В норме", "green"],
  ["N", "—", "Без оценки", "muted"],
];

export default function RiskDistribution({ counts, active, onSelect, range }) {
  const total = LEVELS.reduce((sum, [key]) => sum + (counts?.[key] || 0), 0);
  return (
    <div className="risk-distribution">
      <div
        className="risk-stack"
        role="img"
        aria-label={LEVELS.map(
          ([key, , label]) => `${label}: ${counts?.[key] || 0}`,
        ).join("; ")}
      >
        {LEVELS.filter(([key]) => counts?.[key] > 0).map(([key]) => (
          <span
            key={key}
            className={`stack-${key.toLowerCase()}`}
            style={{ width: `${(counts[key] / total) * 100}%` }}
          />
        ))}
      </div>
      <div className="risk-bars">
        {LEVELS.map(([key, letter, label]) => (
          <button
            type="button"
            key={key}
            className={`risk-bar ${active === key ? "is-active" : ""}`}
            aria-pressed={active === key}
            onClick={() => onSelect(active === key ? "all" : key)}
            title={`Показать параметры: ${label.toLowerCase()}`}
          >
            <span className={`risk-level risk-${key.toLowerCase()}`}>
              {letter}
            </span>
            <span className="risk-name">{label}</span>
            <span className="risk-range">{key === "N" ? "" : range(key)}</span>
            <strong>{counts?.[key] || 0}</strong>
          </button>
        ))}
      </div>
    </div>
  );
}
