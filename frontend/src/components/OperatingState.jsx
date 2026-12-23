import React from "react";

export function operatingStateLabel(data) {
  const label =
    data?.operatingStateLabel || data?.operatingModeLabel || "Нет данных";
  return label.trim().toLowerCase() === "работа" ? "В работе" : label;
}

export default function OperatingState({ data, iconOnly = false }) {
  const label = operatingStateLabel(data);
  const modes = {
    working: "working",
    planned_no_penalty: "working",
    restricted: "restricted",
    startup: "restricted",
    prestop: "restricted",
    repair: "repair",
    cold_reserve: "reserve",
    testing: "testing",
  };
  const mode = modes[data?.operatingState] || "unknown";
  const source =
    data?.operatingStateSource === "repairs"
      ? (data?.repairOrigin === "warehouse" ? "По заявкам из КХД" : "По файлу заявок")
      : "По телеметрии";
  return (
    <span
      className="operating-state"
      aria-label={iconOnly ? label : undefined}
      title={`${label}. ${source}`}
    >
      <span className={`operating-mode-dot mode-${mode}`} aria-hidden="true" />
      {!iconOnly && <span className="operating-state-label">{label}</span>}
    </span>
  );
}

export function OperatingStateLegend() {
  return (
    <div
      className="operating-state-legend"
      aria-label="Обозначения состояния работы"
    >
      {[
        ["in-work-icon", "В работе / Плановый ремонт (без штрафов)"],
        ["declarated-work-icon", "Работа с ограничениями"],
        ["repair-icon", "Аварийный ремонт / Плановый ремонт (со штрафами)"],
        ["cold-reserve-icon", "Холодный резерв"],
        ["search-icon", "Испытания"],
      ].map(([icon, label]) => (
        <span key={icon}>
          <i className={`operating-state-icon ${icon}`} aria-hidden="true" />
          {label}
        </span>
      ))}
    </div>
  );
}
