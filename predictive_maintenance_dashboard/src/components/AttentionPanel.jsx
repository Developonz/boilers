import React from "react";
import Icon from "./Icon";
import { PanelHeader } from "./PlantNavigation";

export default function AttentionPanel({
  parameters = [],
  onSelect,
  onOpenAlerts,
  formatValue,
}) {
  const ranked = parameters
    .filter((p) => !p.alarmSuppressed && ["A", "B", "V"].includes(p.riskLevel))
    .sort((a, b) => Number(b.riskScore || 0) - Number(a.riskScore || 0));
  const assessed = parameters.some((p) => p.model?.evaluated);
  return (
    <section className="panel attention-panel">
      <PanelHeader
        title="Требуют внимания"
        subtitle="Параметры с наибольшими отклонениями"
      >
        <button type="button" className="text-button" onClick={onOpenAlerts}>
          Все предупреждения
          <Icon name="chevron" size={14} />
        </button>
      </PanelHeader>
      {ranked.length ? (
        <div className="attention-list">
          {ranked.slice(0, 5).map((p) => (
            <button
              type="button"
              className="attention-item"
              key={p.column || p.name}
              onClick={() => onSelect(p.name)}
            >
              <span
                className={`attention-level risk-${p.riskLevel.toLowerCase()}`}
              >
                {{ A: "А", B: "Б", V: "В" }[p.riskLevel]}
              </span>
              <span className="attention-description">
                <strong>{p.name}</strong>
                <small>
                  {p.equipment?.length
                    ? p.equipment.map((eq) => eq.name).join(" · ")
                    : p.categoryLabel}
                </small>
              </span>
              <span className="attention-reading">
                <strong
                  className={`tone-${p.riskLevel === "A" ? "red" : "amber"}`}
                >
                  ×{formatValue(p.riskScore, 2)}
                </strong>
                <small>
                  {formatValue(p.current, 2)} {p.unit}
                </small>
              </span>
              <Icon name="chevron" size={15} />
            </button>
          ))}
        </div>
      ) : (
        <div className="attention-empty">
          <Icon name={assessed ? "check" : "minus"} size={24} />
          <strong>
            {assessed ? "Активных отклонений нет" : "Нет индивидуальных оценок"}
          </strong>
          <p>
            {assessed
              ? "Среди оценённых параметров нет активных отклонений."
              : "В выбранный момент модель не оценивает параметры этого котла."}
          </p>
        </div>
      )}
      <div className="attention-footer">
        Выберите параметр, чтобы посмотреть динамику и дать экспертное
        заключение.
      </div>
    </section>
  );
}
