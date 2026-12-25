import {
  formatDateTime,
  formatPercent,
  formatRatio,
  formatSigned,
  formatValue,
  isNum,
  trendClass,
} from "../dashboard/format.js";
import { levelRange, riskOf } from "../dashboard/risk.js";
import ExpertReview from "../ExpertReview";
import { ErrorMessage, LoadingSpinner } from "./DashboardFeedback.jsx";
import Icon from "./Icon";
import { MiniChart } from "./ParameterChart.jsx";
import {
  mechanismReferenceLabel,
  mechanismStatus,
} from "./ParameterDisplays.jsx";
import { Badge } from "./RiskLabels.jsx";
import React, { useEffect, useRef } from "react";

export function ParameterModal({
  diagnostics,
  parameterName,
  detail,
  loading,
  error,
  onClose,
  onRetry,
  tppId,
  boilerId,
  onReviewSaved,
  thresholds,
}) {
  const modalRef = useRef(null);
  useEffect(() => {
    const previous = document.activeElement;
    const overflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    modalRef.current?.querySelector("button")?.focus({ preventScroll: true });
    const handleKey = (event) => {
      if (event.key === "Escape") onClose();
      if (event.key === "Tab") {
        const items = [
          ...(modalRef.current?.querySelectorAll(
            'button:not(:disabled),a[href],input:not(:disabled),select:not(:disabled),textarea:not(:disabled),[tabindex="0"]',
          ) || []),
        ].filter((item) => item.getClientRects().length);
        const first = items[0],
          last = items[items.length - 1];
        if (event.shiftKey && document.activeElement === first) {
          event.preventDefault();
          last?.focus();
        } else if (!event.shiftKey && document.activeElement === last) {
          event.preventDefault();
          first?.focus();
        }
      }
    };
    window.addEventListener("keydown", handleKey);
    return () => {
      window.removeEventListener("keydown", handleKey);
      document.body.style.overflow = overflow;
      if (previous?.isConnected) previous.focus({ preventScroll: true });
    };
  }, [onClose]);

  const isNumeric = detail?.type === "numeric";
  const stateAssessment = detail && !isNumeric ? mechanismStatus(detail) : null;
  const model = detail?.model || null;
  const related = diagnostics?.rules?.filter(r => r.parameters.some(p => p.name === parameterName)) || [];
  const distribution = detail?.distribution
    ? Object.entries(detail.distribution).map(([label, count]) => ({
        label,
        count,
      }))
    : [];

  return (
    <div className="modal-overlay" role="presentation" onClick={onClose}>
      <div
        className="modal-content wide"
        ref={modalRef}
        role="dialog"
        aria-modal="true"
        aria-label={parameterName}
        onClick={(event) => event.stopPropagation()}
      >
        <div className="modal-header">
          <div>
            <h2>{detail?.name || parameterName}</h2>
            {detail && (
              <p className="modal-subtitle">
                {detail.categoryLabel}
                {detail.unit ? ` • ${detail.unit}` : ""} •{" "}
                {isNumeric ? "числовой параметр" : "состояние механизма"}
              </p>
            )}
          </div>
          <button
            type="button"
            className="modal-close"
            onClick={onClose}
            aria-label="Закрыть"
          >
            <Icon name="close" />
          </button>
        </div>

        <div className="modal-body">
          {related.length > 0 && (
            <details className="diag-linked">
              <summary>Связанные правила · {related.length}</summary>
              {related.map(r => <p key={r.id}>{r.id} · {r.event} — {r.label}</p>)}
            </details>
          )}
          {loading && <LoadingSpinner text="Загрузка параметра..." />}

          {!loading && error && (
            <ErrorMessage message={error} onRetry={onRetry} />
          )}

          {!loading && !error && detail && (
            <>
              {isNumeric ? (
                <div className="modal-badges">
                  <Badge
                    level={detail.riskLevel}
                    suppressed={detail.alarmSuppressed}
                  />
                  <span className="modal-risk-name">
                    {detail.alarmSuppressed
                      ? "Индивидуальная тревога скрыта по решению эксперта"
                      : `Уровень: ${riskOf(detail.riskLevel).name}`}
                  </span>
                  {isNum(detail.riskScore) && (
                    <span className="modal-risk-score">
                      отклонение {formatRatio(detail.riskScore)} от обычного
                    </span>
                  )}
                  {model?.roleLabel && (
                    <span className="tag">{model.roleLabel}</span>
                  )}
                  {model?.mainInAlarm && !detail.alarmSuppressed && (
                    <span className="tag warn">главный параметр тревоги</span>
                  )}
                  {detail.frozen && !detail.alarmSuppressed && (
                    <span className="tag warn">
                      без изменения {detail.frozenHours} ч
                    </span>
                  )}
                </div>
              ) : (
                stateAssessment && (
                  <div className="modal-badges">
                    <span
                      className={`tag ${stateAssessment.warning ? "warn" : ""}`}
                    >
                      {stateAssessment.text}
                    </span>
                  </div>
                )
              )}

              {model?.evaluated && (
                <div
                  className="anomaly-scale"
                  aria-label="Шкала уровня отклонения"
                >
                  <strong>Коэффициент отклонения</strong>
                  {["G", "V", "B", "A"].map((level) => (
                    <span
                      key={level}
                      className={`scale-level risk-${level.toLowerCase()}`}
                    >
                      {riskOf(level).label} · {levelRange(level, thresholds)}
                    </span>
                  ))}
                </div>
              )}

              {isNumeric ? (
                <div className="modal-stats">
                  <div className="stat-item">
                    <span className="stat-label">Текущее</span>
                    <span className="stat-value">
                      {formatValue(detail.current, 2)}
                    </span>
                  </div>
                  <div className="stat-item">
                    <span className="stat-label">Ожидаемое для режима</span>
                    <span className="stat-value">
                      {formatValue(model?.expected, 2)}
                    </span>
                  </div>
                  <div className="stat-item">
                    <span className="stat-label">Норма режима</span>
                    <span className="stat-value">
                      {detail.norm?.label || "—"}
                    </span>
                  </div>
                  <div className="stat-item">
                    <span className="stat-label">От ожидания</span>
                    <span
                      className={`stat-value ${Number(model?.deviation) < 0 ? "trend-down" : "trend-up"}`}
                    >
                      {formatSigned(model?.deviation, 2)}
                    </span>
                  </div>
                  <div className="stat-item">
                    <span className="stat-label">Вклад в отклонение котла</span>
                    <span className="stat-value">
                      {isNum(model?.contributionPct)
                        ? `${formatValue(model.contributionPct, 1)}%`
                        : "—"}
                    </span>
                  </div>
                  <div className="stat-item">
                    <span className="stat-label">Изменение за окно</span>
                    <span
                      className={`stat-value ${trendClass(detail.trendDirection)}`}
                    >
                      {formatPercent(detail.changePct)}
                    </span>
                  </div>
                  <div className="stat-item">
                    <span className="stat-label">Минимум за окно</span>
                    <span className="stat-value">
                      {formatValue(detail.min, 2)}
                    </span>
                  </div>
                  <div className="stat-item">
                    <span className="stat-label">Максимум за окно</span>
                    <span className="stat-value">
                      {formatValue(detail.max, 2)}
                    </span>
                  </div>
                </div>
              ) : (
                <div className="modal-stats">
                  <div className="stat-item">
                    <span className="stat-label">Текущее</span>
                    <span className="stat-value">
                      {detail.currentLabel || "Нет данных"}
                    </span>
                  </div>
                  {detail.usualState && (
                    <div className="stat-item">
                      <span className="stat-label">
                        {mechanismReferenceLabel(detail)}
                      </span>
                      <span className="stat-value">{detail.usualState}</span>
                    </div>
                  )}
                </div>
              )}

              {detail.riskReasons && detail.riskReasons.length > 0 && (
                <div className="modal-block">
                  <h3>Оценка</h3>
                  <ul className="reason-list">
                    {detail.riskReasons.map((reason, index) => (
                      <li key={index}>{reason}</li>
                    ))}
                  </ul>
                </div>
              )}

              {detail.equipment?.length > 0 && (
                <div className="modal-block equipment">
                  <h3>Связанное оборудование</h3>
                  <p>
                    {detail.equipment
                      .map((eq) => eq.name + (eq.code ? ` (${eq.code})` : ""))
                      .join(", ")}
                  </p>
                </div>
              )}

              <ExpertReview
                key={`${detail.column}:${detail.asOf}`}
                detail={detail}
                tppId={tppId}
                boilerId={boilerId}
                onSaved={onReviewSaved}
              />
              {(isNumeric || detail.recommendation) && (
                <div className="modal-block recommendation">
                  <h3>
                    {detail.expertReview
                      ? "Исходная рекомендация модели"
                      : "Рекомендация"}
                  </h3>
                  <p>
                    {detail.recommendation ||
                      "Проверить оборудование, связанное с параметром."}
                  </p>
                </div>
              )}

              {isNumeric && (
                <div className="modal-chart">
                  <h3>
                    Динамика за {detail.windowHours ?? "--"} ч: значение и норма
                    режима
                  </h3>
                  <MiniChart timeline={detail.timeline} unit={detail.unit} />
                </div>
              )}

              {!isNumeric && distribution.length > 0 && (
                <div className="modal-block">
                  <h3>Распределение значений за окно</h3>
                  <div className="distribution-list">
                    {distribution.map((item) => {
                      const total = distribution.reduce(
                        (sum, entry) => sum + entry.count,
                        0,
                      );
                      const percent = total
                        ? Math.round((item.count / total) * 100)
                        : 0;
                      return (
                        <div key={item.label} className="distribution-row">
                          <span className="distribution-label">
                            {item.label}
                          </span>
                          <span className="bar-track">
                            <span
                              className="bar-fill bar-g"
                              style={{ width: `${percent}%` }}
                            />
                          </span>
                          <span className="distribution-value">
                            {item.count} ч • {percent}%
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              <div className="modal-meta">
                <span>
                  Канал источника: <code>{detail.column}</code>
                </span>
                <span>
                  Часов с данными: <strong>{detail.count ?? "--"}</strong>
                </span>
                <span>
                  Момент оценки: <strong>{formatDateTime(detail.asOf)}</strong>
                </span>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
