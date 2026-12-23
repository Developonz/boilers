import { formatValue, isNum } from "../dashboard/format.js";
import React from "react";

export function ClassifierRisk({ data }) {
  if (data?.kind === "lifetime") {
    const valid = data.status === "ok" && isNum(data.hours);
    const hours = Number(data.hours);
    const value = valid
      ? hours >= 48
        ? `${formatValue(hours / 24, 1)} дн.`
        : `${formatValue(hours, 0)} ч`
      : "Нет оценки";
    const interval =
      isNum(data.lowerHours) && isNum(data.upperHours)
        ? ` Интервал 10–90%: ${formatValue(data.lowerHours, 0)}–${formatValue(data.upperHours, 0)} ч.`
        : "";
    return (
      <div
        className="is-big"
        title={
          valid
            ? `Медианный срок от выбранного момента.${interval}`
            : data.reason || "Нет оценки срока"
        }
      >
        <span>Время до аварии</span>
        <strong>{value}</strong>
      </div>
    );
  }
  const assessed = data?.status === "ok" && typeof data.risk === "boolean";
  const label = assessed ? (data.risk ? "Есть" : "Нет") : "Нет оценки";
  const horizon = data?.horizonHours;
  const span = horizon
    ? horizon % 24 === 0
      ? `${horizon / 24} дн.`
      : `${horizon} ч`
    : "не задан";
  return (
    <div
      className="is-big"
      title={
        assessed
          ? `Риск останова, горизонт ${span}.`
          : data?.reason || "Классификатор не подключён"
      }
    >
      <span>Риск останова · {span}</span>
      <strong
        className={assessed ? (data.risk ? "tone-red" : "tone-green") : ""}
      >
        {assessed
          ? data.risk
            ? "Есть риск останова"
            : "Риск не выявлен"
          : label}
      </strong>
      {!assessed && <small>{data?.reason || "Классификатор не подключён"}</small>}
    </div>
  );
}
