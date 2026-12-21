import { levelRange, riskOf } from "../dashboard/risk.js";
import { EmptyState } from "./DashboardFeedback.jsx";
import RiskDistribution from "./RiskDistribution";
import React from "react";

export function ModelNote({ parameter }) {
  const model = parameter?.model;
  if (!model) return null;
  if (!model.evaluated) {
    return (
      <p className="sensor-model-note is-muted">
        {model.notEvaluatedReason || model.roleLabel}
      </p>
    );
  }
  return null;
}

export function Badge({ level, suppressed = false }) {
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

export function RiskBars({ byRisk, activeRisk, onSelect, thresholds }) {
  return (
    <RiskDistribution
      counts={byRisk}
      active={activeRisk}
      onSelect={onSelect}
      range={(level) => levelRange(level, thresholds)}
    />
  );
}

export function CategoryBlocks({ categories, activeCategory, onSelect }) {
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
