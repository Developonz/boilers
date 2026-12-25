import React from "react";
import Icon from "./Icon";
import { operatingStateLabel } from "./OperatingState";
import { BlockLoading } from "./LoadingBlocks";

const number = (value, digits = 1) =>
  value !== null &&
  value !== undefined &&
  value !== "" &&
  Number.isFinite(Number(value))
    ? new Intl.NumberFormat("ru-RU", { maximumFractionDigits: digits }).format(
        Number(value),
      )
    : "—";
const mode = (value) =>
  ["working", "planned_no_penalty"].includes(value)
    ? "working"
    : ["restricted", "startup", "prestop"].includes(value)
      ? "restricted"
      : value === "repair"
        ? "repair"
        : value === "cold_reserve"
          ? "reserve"
          : "unknown";

export function StationTabs({ stations, selected, onSelect, loading }) {
  return (
    <nav className="station-tabs" aria-label="Тепловые электростанции">
      <span className="nav-label">Станция</span>
      {stations.map((station) => (
        <button
          type="button"
          key={station.id}
          className={station.id === selected ? "active" : ""}
          aria-pressed={station.id === selected}
          onClick={() => onSelect(station.id)}
        >
          {station.name}
        </button>
      ))}
      {!stations.length && (
        <span className="muted">
          {loading ? "Загрузка станций…" : "Нет доступных станций"}
        </span>
      )}
    </nav>
  );
}

export function BoilerStrip({ units, selected, onSelect, loading }) {
  return (
    <div className="boiler-strip" aria-label="Котлоагрегаты станции">
      {units.map((unit) => (
        <button
          type="button"
          key={unit.id}
          className={`boiler-tile ${unit.id === selected ? "active" : ""}`}
          aria-pressed={unit.id === selected}
          aria-label={`Выбрать ${unit.name}`}
          onClick={() => onSelect(unit.id)}
        >
          <span className="boiler-tile-head">
            <strong>{unit.name}</strong>
            <span>{unit.description?.split(" ")[0] || "Котлоагрегат"}</span>
          </span>
          {["queued", "running", "loading"].includes(unit.calculationStatus) && !unit.operatingState ? (
            <span className="boiler-pending loading-block">
              <span className="skeleton-line" />
              <span className="skeleton-line" />
              <BlockLoading
                compact
                label={
                  { queued: "В очереди", running: "Расчёт…", loading: "Получаем данные…" }[
                    unit.calculationStatus
                  ]
                }
              />
            </span>
          ) : (
            <>
              <span className={`boiler-mode mode-${mode(unit.operatingState)}`}>
                <i />
                <span
                  className="boiler-mode-text"
                  title={unit.dataError || operatingStateLabel(unit)}
                >
                  {unit.calculationStatus === "failed" && !unit.operatingState
                    ? "Данные не загрузились"
                    : operatingStateLabel(unit)}
                </span>
              </span>
              <span className="boiler-value">
                <span>Пар</span>
                <strong>
                  {number(unit.steamOutputTph, 2)}
                  <small> т/ч</small>
                </strong>
              </span>
              <span className="boiler-value">
                <span>{unit.healthMethod === "aakr-ratio-v1" ? "ААКР" : "КОС"}</span>
                <strong
                  className={
                    unit.healthScore === null || unit.healthScore === undefined
                      ? ""
                      : unit.healthScore < 50
                        ? "tone-red"
                        : unit.healthScore < 75
                          ? "tone-amber"
                          : "tone-green"
                  }
                >
                  {number(unit.healthScore, 0)}
                  <small> / 100</small>
                </strong>
              </span>
            </>
          )}
        </button>
      ))}
      {loading && !units.length && (
        <span className="muted strip-loading">Загрузка котлоагрегатов…</span>
      )}
      {!loading && !units.length && (
        <span className="muted strip-loading">
          Для этой станции нет доступных котлоагрегатов
        </span>
      )}
    </div>
  );
}

export function PanelHeader({ title, subtitle, children }) {
  return (
    <div className="panel-header">
      <div>
        <h2>{title}</h2>
        {subtitle && <span className="panel-subtitle">{subtitle}</span>}
      </div>
      {children}
    </div>
  );
}

export function QuickTrends({ counts, selected, onSelect }) {
  const items = [
    ["increasing", "Растут", "arrowUp"],
    ["decreasing", "Падают", "arrowDown"],
    ["stable", "Стабильны", "minus"],
  ];
  return (
    <div className="quick-trends">
      {items.map(([id, label, icon]) => (
        <button
          type="button"
          key={id}
          className={`trend-summary-item ${id} ${selected === id ? "is-active" : ""}`}
          aria-pressed={selected === id}
          onClick={() => onSelect(id)}
        >
          <Icon name={icon} />
          <span>{label}</span>
          <strong>{counts?.[id] ?? 0}</strong>
        </button>
      ))}
    </div>
  );
}
