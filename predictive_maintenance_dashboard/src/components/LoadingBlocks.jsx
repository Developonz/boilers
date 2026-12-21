import React from "react";
import OperatingState from './OperatingState';

export function BlockLoading({ label = "Расчёт…", compact = false }) {
  return (
    <span
      className={`block-loading ${compact ? "is-compact" : ""}`}
      role="status"
    >
      <span className="inline-loader" aria-hidden="true" />
      <span>{label}</span>
    </span>
  );
}

function Ghost({ className = "" }) {
  return <span className={`skeleton-line ${className}`} aria-hidden="true" />;
}

export function DashboardSkeleton({ tab, status, operatingState }) {
  const paused = operatingState?.assessmentPaused;
  const label =
    paused ? 'Загрузка параметров. Оценка моделями не выполняется.' :
    status === "queued" ? "Котёл ожидает расчёта…" : "Расчёт выбранного котла…";
  return (
    <div className="dashboard-skeleton" aria-busy="true" aria-label={label}>
      <div className="calculation-notice" role="status">
        <span className="inline-loader" />
        {label}
      </div>
      <section className="equipment-status-strip">
        {[
          "Состояние работы",
          "Коэффициент технического состояния",
          "Риск останова",
          "Наибольшее отклонение",
        ].map((title) => (
          <div className="is-big loading-block" key={title}>
            <span>{title}</span>
            {title === 'Состояние работы' && operatingState?.operatingState ? (
              <strong><OperatingState data={operatingState} /></strong>
            ) : paused ? (
              <strong>{title === 'Риск останова' ? 'Не применяется' : 'Нет оценки'}</strong>
            ) : <><Ghost /><BlockLoading compact /></>}
          </div>
        ))}
      </section>
      <nav className="unit-tabs" aria-label="Разделы выбранного котлоагрегата">
        {[
          ["overview", "Обзор"],
          ["parameters", "Параметры"],
          ["alerts", "Предупреждения"],
        ].map(([id, text]) => (
          <span
            key={id}
            className={`skeleton-tab ${tab === id ? "active" : ""}`}
          >
            {text}
          </span>
        ))}
      </nav>
      {tab === "overview" ? (
        <div className="overview-content">
          <div className="overview-primary">
            <section className="panel loading-block skeleton-chart">
              <h2>Коэффициент технического состояния</h2>
              <div className="ghost-chart" />
              <BlockLoading label={paused ? 'Загрузка данных…' : undefined} />
            </section>
            <section className="panel loading-block">
              <h2>Параметры, требующие внимания</h2>
              {[1, 2, 3, 4].map((i) => (
                <Ghost key={i} />
              ))}
              <BlockLoading label={paused ? 'Загрузка данных…' : undefined} />
            </section>
          </div>
          <div className="analysis-grid">
            {["Категории и тренды", "Распределение отклонений"].map((title) => (
              <section className="panel loading-block" key={title}>
                <h2>{title}</h2>
                {[1, 2, 3, 4].map((i) => (
                  <Ghost key={i} />
                ))}
                <BlockLoading label={paused ? 'Загрузка данных…' : undefined} />
              </section>
            ))}
          </div>
        </div>
      ) : (
        <section className="panel loading-block skeleton-table">
          <h2>{tab === "alerts" ? "Предупреждения" : "Параметры"}</h2>
          {[1, 2, 3, 4, 5, 6].map((i) => (
            <Ghost key={i} />
          ))}
          <BlockLoading label={paused ? 'Загрузка данных…' : undefined} />
        </section>
      )}
    </div>
  );
}

export function FleetSkeleton({ stations = [] }) {
  return (
    <div className="fleet-view" aria-busy="true">
      <div className="fleet-metrics">
        {[
          "Станций",
          "Котлоагрегатов в работе",
          "Средний КТС",
          "Агрегатов с отклонениями",
        ].map((title) => (
          <article className="loading-block" key={title}>
            <span>{title}</span>
            <Ghost />
            <BlockLoading compact />
          </article>
        ))}
      </div>
      <div className="fleet-stations">
        {(stations.length
          ? stations
          : [{ id: "loading", name: "Станции" }]
        ).map((station) => (
          <section
            className="station-card fleet-station-row loading-block"
            key={station.id}
          >
            <div className="fleet-station-title">
              <strong>{station.name}</strong>
            </div>
            <div className="fleet-boilers">
              {Array.from({ length: station.ka_count || 3 }, (_, i) => (
                <div className="fleet-boiler loading-block" key={i}>
                  <Ghost />
                  <Ghost />
                  <BlockLoading compact />
                </div>
              ))}
            </div>
          </section>
        ))}
      </div>
    </div>
  );
}
