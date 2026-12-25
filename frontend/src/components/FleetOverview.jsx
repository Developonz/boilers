import React from "react";
import OperatingState, { OperatingStateLegend } from "./OperatingState";
import { BlockLoading, FleetSkeleton } from "./LoadingBlocks";

export default function FleetOverview({
  data,
  loading,
  error,
  onRetry,
  onOpenUnit,
  formatValue,
  stations,
}) {
  if (loading && !data) return <FleetSkeleton stations={stations} />;
  if (!data)
    return (
      <div className="alerts-empty">
        <p>{error || "Состояние станций пока не получено"}</p>
        {error && (
          <button
            className="action-button"
            type="button"
            onClick={() => onRetry({ force: true })}
          >
            Повторить
          </button>
        )}
      </div>
    );
  const s = data.summary || {};
  const progress = data.calculation;
  const partial = progress && !progress.complete;
  return (
    <div className="fleet-view">
      {data.notice && <div className="inline-notice">{data.notice}</div>}
      {error && (
        <div className="inline-error">
          {error}
          <button type="button" onClick={() => onRetry({ force: true })}>
            Повторить
          </button>
        </div>
      )}
      {partial && (
        <div className="calculation-notice" role="status">
          <span className="inline-loader" />
          Готово {progress.ready} из {progress.total} котлоагрегатов. Остальные
          рассчитываются в фоне.
          {progress.failed > 0 && <span>Ошибки: {progress.failed}</span>}
        </div>
      )}
      <div className="fleet-metrics">
        <article>
          <span>Станций</span>
          <strong>{s.stationsTotal ?? "—"}</strong>
          <small>{s.unitsTotal ?? "—"} котлоагрегатов</small>
        </article>
        <article>
          <span>Котлоагрегатов в работе</span>
          <strong className="tone-green">
            {partial && !progress.ready
              ? "—"
              : (s.unitsRunning ?? s.unitsOnline ?? "—")}
            <small> / {s.unitsTotal ?? "—"}</small>
          </strong>
        </article>
        <article>
          <span>Средняя оценка ААКР</span>
          <strong>
            {formatValue(s.averageHealth, 0)}
            <small> / 100</small>
          </strong>
          {partial && <small>По рассчитанным котлам</small>}
        </article>
        <article>
          <span>Агрегатов с отклонениями</span>
          <strong className={s.unitsWithDeviations ? "tone-amber" : ""}>
            {partial && !progress.ready
              ? "—"
              : (s.unitsWithDeviations ??
                (s.unitsAttention || 0) + (s.unitsCritical || 0))}
          </strong>
          <small>{s.unitsCritical ?? 0} с критическими отклонениями</small>
        </article>
      </div>
      <div className="fleet-stations">
        {(data.stations || []).map((station) => {
          const units = station.units || [];
          const focus =
            units.find((u) => u.classifier?.risk === true) ||
            units.find((u) => u.healthScore !== null && u.healthScore < 50) ||
            units.find((u) => u.operatingState === "working") ||
            units[0];
          return (
            <section
              key={station.id}
              className="station-card fleet-station-row"
              style={{
                "--fleet-unit-columns": Math.min(
                  4,
                  Math.max(1, Math.ceil(units.length / 2)),
                ),
              }}
            >
              <div className="fleet-station-title">
                <button
                  type="button"
                  disabled={!focus}
                  onClick={() => focus && onOpenUnit(station.id, focus.id)}
                >
                  {station.name}
                </button>
                <span>Котлоагрегатов: {units.length}</span>
              </div>
              <div className="fleet-boilers">
                {units.map((unit) => {
                  const classifier = unit.classifier;
                  const pending = !unit.dataAvailable && ["queued", "running"].includes(
                    unit.calculationStatus,
                  );
                  const assessed =
                    classifier?.status === "ok" &&
                    typeof classifier.risk === "boolean";
                  const tone =
                    unit.healthScore === null || unit.healthScore === undefined
                      ? "muted"
                      : unit.healthScore < 50
                        ? "red"
                        : unit.healthScore < 75
                          ? "amber"
                          : "green";
                  return (
                    <button
                      type="button"
                      key={unit.id}
                      className={`fleet-boiler ${pending ? "is-calculating" : ""}`}
                      aria-busy={pending}
                      aria-label={`Открыть ${station.name}, ${unit.name}`}
                      onClick={() => onOpenUnit(station.id, unit.id)}
                    >
                      <span className="fleet-boiler-name">
                        {unit.name}
                        <span className={`fleet-boiler-score tone-${tone}`}>
                          {pending ? "—" : formatValue(unit.healthScore, 0)}
                          <small> {unit.healthMethod === "aakr-ratio-v1" ? "ААКР" : "КОС"}</small>
                        </span>
                      </span>
                      {pending ? (
                        <div className="fleet-pending loading-block">
                          <span className="skeleton-line" />
                          <BlockLoading
                            compact
                            label={
                              unit.calculationStatus === "running"
                                ? "Расчёт…"
                                : "В очереди"
                            }
                          />
                        </div>
                      ) : (
                        <>
                          <OperatingState data={unit} />
                          <span
                            className={`fleet-boiler-risk ${assessed ? (classifier.risk ? "has-risk" : "no-risk") : "unknown-risk"}`}
                          >
                            {assessed
                              ? classifier.risk
                                ? "Есть риск останова"
                                : "Риск не выявлен"
                            : unit.calculationStatus === "failed"
                              ? "Ошибка расчёта"
                              : unit.calculationStatus === "cancelled"
                                ? "Расчёт отложен"
                                : "Риск: нет оценки"}
                          </span>
                        </>
                      )}
                    </button>
                  );
                })}
              </div>
            </section>
          );
        })}
      </div>
      <OperatingStateLegend />
    </div>
  );
}
