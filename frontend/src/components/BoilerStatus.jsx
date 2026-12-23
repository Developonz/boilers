import { formatValue, isNum } from "../dashboard/format.js";
import { ClassifierRisk } from "./ClassifierRisk.jsx";
import OperatingState from "./OperatingState";
import { healthTone } from "./ParameterDisplays.jsx";
import React from "react";

export function BoilerStatus({ openParameter, overview, summary }) {
  return (
    <section
      className="equipment-status-strip"
      aria-label="Режим и техническое состояние агрегата"
    >
      <div className="is-big">
        <span>Состояние работы</span>
        <strong>
          <OperatingState data={overview} />
        </strong>
        {overview?.operatingStateSource !== "repairs" && (
          <small>По телеметрии</small>
        )}
      </div>
      <div className="is-big health-status">
        <span>Коэффициент технического состояния</span>
        <strong className={`tone-${healthTone(summary?.healthScore)}`}>
          {isNum(summary?.healthScore)
            ? formatValue(summary.healthScore, 0)
            : "Нет оценки"}
          {isNum(summary?.healthScore) && <small> / 100</small>}
        </strong>
        {!isNum(summary?.healthScore) && (summary?.healthTrend || overview?.dataError) && (
          <small>{summary?.healthTrend || overview.dataError}</small>
        )}
        <span className="health-meter">
          <i
            style={{
              width: `${Math.max(0, Math.min(100, Number(summary?.healthScore) || 0))}%`,
            }}
          />
        </span>
      </div>
      <ClassifierRisk
        data={
          overview?.assessment || overview?.classifier || summary?.classifier
        }
      />
      <div className="is-big worst-status">
        <span>Наибольшее отклонение</span>
        <button
          type="button"
          disabled={!summary?.worst}
          onClick={() => openParameter(summary?.worst?.name)}
        >
          <strong className="worst-sensor-name" title={summary?.worst?.name}>
            {summary?.worst?.name || "Нет оценённых параметров"}
          </strong>
        </button>
      </div>
    </section>
  );
}
