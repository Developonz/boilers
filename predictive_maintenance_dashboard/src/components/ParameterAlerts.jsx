import { formatRatio, formatValue, isNum } from "../dashboard/format.js";
import { ALERT_LEVELS, riskOf } from "../dashboard/risk.js";
import { EmptyState } from "./DashboardFeedback.jsx";
import Icon from "./Icon";
import { Badge } from "./RiskLabels.jsx";
import React, { useMemo, useState } from "react";

export function AlertList({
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
                        onClick={() => onSelect(sensor.name, sensor.column)}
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
                      <span>Коэффициент отклонения</span>
                      <strong>{formatRatio(alert.riskScore)}</strong>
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
