import React from "react";
import Icon from "./Icon";

export default function RejectedParameters({ parameters, onSelect }) {
  const rejected = parameters.filter(
    (p) => p.alarmSuppressed || p.expertReview?.decision === "rejected",
  );
  return (
    <details className="rejected-parameters">
      <summary>
        <span>Отклонённые параметры</span>
        <b>{rejected.length}</b>
        <Icon name="down" size={15} />
      </summary>
      <p>
        Тревоги этих параметров скрыты экспертным решением. Откройте проверку,
        чтобы отменить опровержение и вернуть датчик в мониторинг.
      </p>
      {rejected.length ? (
        <div className="rejected-list">
          {rejected.map((p) => (
            <button
              type="button"
              key={p.column || p.name}
              onClick={() => onSelect(p.name)}
            >
              <span>
                <strong>{p.name}</strong>
                <small>
                  {p.expertReview?.comment ||
                    p.equipment?.map((eq) => eq.name).join(", ") ||
                    "Тревога опровергнута"}
                </small>
              </span>
              <span className="text-button">
                Пересмотреть решение
                <Icon name="chevron" size={14} />
              </span>
            </button>
          ))}
        </div>
      ) : (
        <div className="rejected-empty">Отклонённых параметров нет.</div>
      )}
    </details>
  );
}
