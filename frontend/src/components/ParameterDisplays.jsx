import { formatRatio, isNum, trendClass } from "../dashboard/format.js";
import { EmptyState } from "./DashboardFeedback.jsx";
import { Badge, ModelNote } from "./RiskLabels.jsx";
import React from "react";

export function healthTone(score) {
  if (!isNum(score)) return "blue";
  if (Number(score) < 50) return "red";
  if (Number(score) < 75) return "amber";
  return "green";
}

export function levelTone(level) {
  if (level === "A") return "red";
  if (level === "B" || level === "V") return "amber";
  if (level === "G") return "green";
  return "blue";
}

export function mechanismStatus(state) {
  if (state.alarmSuppressed) {
    return { text: "Тревога опровергнута экспертом" };
  }
  if (!state.currentLabel) return null;
  const check = state.stateCheck?.status;
  if (check === "alert")
    return { text: "Устойчивое расхождение с током двигателя", warning: true };
  if (check === "mismatch")
    return { text: "Состояние расходится с током двигателя", warning: true };
  if (check === "consistent") return { text: "Согласуется с током двигателя" };
  if (check === "transition_grace")
    return { text: "После переключения состояния" };
  if (check === "unknown_state_or_current")
    return { text: "Недостаточно данных для сверки с током" };
  if (state.usualState && state.unusual) {
    return state.usualStateSource === "history"
      ? { text: "Реже встречается в этом режиме" }
      : { text: "Отличается от обычного состояния" };
  }
  return null;
}

export function mechanismReferenceLabel(state) {
  return state.usualStateSource === "history"
    ? "Чаще в этом режиме"
    : "Обычное состояние";
}

function SensorCard({ parameter, onSelect }) {
  const isNumeric = parameter.type === "numeric";
  const tone = levelTone(parameter.riskLevel);
  const state = isNumeric ? null : mechanismStatus(parameter);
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
        {isNumeric && (
          <Badge
            level={parameter.riskLevel}
            suppressed={parameter.alarmSuppressed}
          />
        )}
      </div>
      <h3>{parameter.name}</h3>
      <div className="sensor-reading">
        <strong>
          {isNumeric
            ? formatRatio(parameter.riskScore)
            : parameter.currentLabel || "Нет данных"}
        </strong>
      </div>
      {state && (
        <div
          className={`sensor-state-visual ${state.warning ? "is-unusual" : ""}`}
        >
          {state.text}
        </div>
      )}
      <div className="sensor-card-foot">
        <span>{isNumeric ? "Коэффициент отклонения" : "Дискретный канал"}</span>
        {isNumeric ? (
          <span className={trendClass(parameter.trendDirection)}>
            {parameter.trendLabel || "стабильно"}
          </span>
        ) : (
          parameter.usualState && (
            <span>
              {mechanismReferenceLabel(parameter)}: {parameter.usualState}
            </span>
          )
        )}
      </div>
      {isNumeric && <ModelNote parameter={parameter} />}
    </article>
  );
}

export function StateCards({ states, onSelect }) {
  if (!states || states.length === 0) {
    return <EmptyState text="Нет данных о состоянии механизмов" />;
  }
  return (
    <div className="state-grid">
      {states.map((state) => {
        const assessment = mechanismStatus(state);
        return (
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
                className={`state-code is-text ${assessment?.warning ? "is-unusual" : ""}`}
              >
                {state.currentLabel || "Нет данных"}
              </span>
            </div>
            {state.usualState && (
              <p className="state-card-note">
                {mechanismReferenceLabel(state)}: {state.usualState}
              </p>
            )}
            {assessment && (
              <p
                className={`state-card-note ${assessment.warning ? "trend-up" : ""}`}
              >
                {assessment.text}
              </p>
            )}
          </article>
        );
      })}
    </div>
  );
}

export function DiagnosticsPanels({ frozen, unavailable, missing, onSelect }) {
  const empty = unavailable || [];
  const unmatched = missing || [];
  const hasFrozen = frozen && frozen.length > 0;
  if (!hasFrozen && !empty.length && !unmatched.length) {
    return (
      <EmptyState text="Проблем с каналами не обнаружено" />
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
                <button type="button" onClick={() => onSelect(item.name, item.column)}>
                  {item.name}
                </button>
                <span>{item.hours} ч</span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {empty.length > 0 && (
        <div className="diagnostics-card">
          <div className="diagnostics-header">
            <span className="diagnostics-title">Нет значений за период расчёта</span>
            <span className="diagnostics-count">{empty.length}</span>
          </div>
          <p className="diagnostics-note">
            В расчётном окне нет ни одного пригодного почасового значения. В исходной телеметрии могут быть отдельные записи.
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
      {unmatched.length > 0 && (
        <div className="diagnostics-card">
          <div className="diagnostics-header">
            <span className="diagnostics-title">Не найдены входы модели</span>
            <span className="diagnostics-count">{unmatched.length}</span>
          </div>
          <p className="diagnostics-note">
            Модель не нашла ожидаемый столбец. Проверьте название и привязку канала.
          </p>
          <ul className="diagnostics-list muted-list">
            {unmatched.map((item) => (
              <li key={item.column}>
                <span className="static-name" title={item.column}>{item.name}</span>
                <span>нет столбца</span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

export const MemoSensorCard = React.memo(SensorCard);
