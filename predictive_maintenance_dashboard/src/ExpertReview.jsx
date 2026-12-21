import React, { useEffect, useRef, useState } from "react";
import { authFetch } from "./lib/auth";
import { getApiUrl } from "./lib/api-url";

const TYPES = {
  sensor_fault: "Неисправность датчика",
  equipment_fault: "Проблема оборудования",
  process_anomaly: "Технологическое отклонение",
  false_alarm: "Ложная тревога",
  regime_change: "Штатная смена режима",
};

export function ModelAccuracy({ value, metric = "precision" }) {
  const labels = {
    precision: "Precision",
    average_precision: "AP",
    accuracy: "Accuracy",
    recall: "Recall",
    f1: "F1",
    roc_auc: "ROC AUC",
  };
  const known = typeof value === "number" && Number.isFinite(value);
  const percent = ["precision", "accuracy", "recall"].includes(metric);
  return (
    <div className="model-accuracy" aria-label="Точность модели">
      <span>Точность модели</span>
      <strong>
        {known
          ? `${labels[metric] || metric}: ${new Intl.NumberFormat("ru-RU", { maximumFractionDigits: percent ? 1 : 3 }).format(percent ? value * 100 : value)}${percent ? "%" : ""}`
          : "Не указана"}
      </strong>
    </div>
  );
}

export default function ExpertReview({ detail, tppId, boilerId, onSaved }) {
  const [capability, setCapability] = useState(null);
  const [decision, setDecision] = useState(null);
  const [problem, setProblem] = useState("");
  const [comment, setComment] = useState("");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const [saved, setSaved] = useState(false);
  const [binding, setBinding] = useState("");
  const mounted = useRef(true);
  const review = detail.expertReview;
  const observation =
    detail.observations?.find((item) => String(item.equipment_id) === binding) ||
    detail.observations?.[0];
  useEffect(() => {
    let active = true;
    mounted.current = true;
    authFetch(`${getApiUrl()}/api/expert-review-capabilities`, { cache: "no-store" })
      .then(async (response) => {
        if (!response.ok)
          throw new Error("Не удалось проверить доступность экспертной проверки");
        return response.json();
      })
      .then((value) => {
        if (active) setCapability(value);
      })
      .catch((err) => {
        if (active) setCapability({ canReview: false, reason: err.message });
      });
    return () => {
      active = false;
      mounted.current = false;
    };
  }, []);

  async function save({ withdraw = false } = {}) {
    const target = withdraw ? review : observation;
    const nextDecision = withdraw ? "withdrawn" : decision;
    const nextProblem = withdraw ? review?.problem_type : problem;
    if (
      !target ||
      !nextDecision ||
      !nextProblem ||
      saving ||
      !capability?.canReview
    )
      return;
    if (withdraw && review?.decision !== "rejected") return;
    setSaving(true);
    setError("");
    setSaved(false);
    try {
      const response = await authFetch(`${getApiUrl()}/api/expert-reviews`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          tpp_id: tppId,
          boiler_id: boilerId,
          equipment_id: target.equipment_id,
          observation_id: target.observation_id,
          decision: nextDecision,
          problem_type: nextProblem,
          comment: withdraw
            ? "Опровержение отменено. Датчик возвращён в мониторинг."
            : comment,
          supersedes_id: review?.id ?? null,
        }),
      });
      const body = await response.json();
      if (!response.ok)
        throw new Error(
          typeof body.detail === "string"
            ? body.detail
            : "Решение не сохранено. Проверьте поля и подключение.",
        );
      if (!mounted.current) return;
      setSaved(true);
      setDecision(null);
      setComment("");
      // Saving succeeded even if a subsequent dashboard refresh fails.
      await onSaved(body);
    } catch (err) {
      setError(err.message || "Не удалось сохранить решение");
    } finally {
      setSaving(false);
    }
  }

  const disabled = saving || !capability?.canReview || !observation;
  return (
    <section
      className="expert-review modal-block"
      aria-label="Экспертная проверка"
    >
      <h3>Экспертная проверка</h3>
      {capability?.demo && (
        <p className="expert-review-note">
          Тестовый режим: решения сохраняются только до перезапуска локального
          сервера. Рабочая база данных не используется.
        </p>
      )}
      {review && (
        <p className="expert-review-status">
          <strong>
            {review.decision === "rejected"
              ? "Тревога опровергнута"
              : review.decision === "withdrawn"
                ? "Опровержение отменено"
                : "Проблема подтверждена"}
          </strong>
          {" · "}
          {review.decision === "withdrawn"
            ? "Датчик возвращён в мониторинг"
            : TYPES[review.problem_type] || review.problem_type}
          {review.problem_type === "equipment_fault" &&
          detail.observations?.find((item) => item.equipment_id === review.equipment_id)
            ?.equipment_name
            ? ` · ${detail.observations.find((item) => item.equipment_id === review.equipment_id).equipment_name}`
            : ""}
          {" · "}
          {new Date(review.created_at).toLocaleString("ru-RU")}
          {review.comment && (
            <span className="expert-review-comment">{review.comment}</span>
          )}
          {review.observation_timestamp && (
            <span className="expert-review-comment">
              Решение по наблюдению за{" "}
              {new Date(review.observation_timestamp).toLocaleString("ru-RU")}
            </span>
          )}
        </p>
      )}
      <p>
        Проверяется час:{" "}
        <strong>
          {detail.asOf ? new Date(detail.asOf).toLocaleString("ru-RU") : "—"}
        </strong>
        . Опровержение скрывает тревоги этого датчика до смены модели
        отклонений. Исходные оценки сохраняются.
      </p>
      <div className="expert-review-actions">
        {review?.decision === "rejected" && capability?.canWithdraw && (
          <button
            type="button"
            disabled={saving || !capability?.canReview}
            onClick={() => save({ withdraw: true })}
          >
            {saving ? "Сохранение…" : "Отменить опровержение"}
          </button>
        )}
        <button
          type="button"
          disabled={disabled}
          onClick={() => {
            setDecision("confirmed");
            setProblem("");
            setSaved(false);
          }}
        >
          Подтвердить проблему
        </button>
        <button
          type="button"
          disabled={disabled}
          onClick={() => {
            setDecision("rejected");
            setProblem("false_alarm");
            setSaved(false);
          }}
        >
          Опровергнуть тревогу
        </button>
      </div>
      {!observation && (
        <p className="expert-review-note">
          Проверка станет доступна после сохранения оценки в PostgreSQL.
        </p>
      )}
      {capability && !capability.canReview && (
        <p className="expert-review-note">{capability.reason}</p>
      )}
      {decision && (
        <div className="expert-review-form">
          <label>
            Результат проверки
            <select
              aria-label="Тип проблемы"
              value={problem}
              onChange={(event) => setProblem(event.target.value)}
              disabled={saving}
            >
              <option value="">Выберите тип проблемы</option>
              {Object.entries(TYPES)
                .filter(
                  ([type]) =>
                    (decision === "confirmed") ===
                    [
                      "sensor_fault",
                      "equipment_fault",
                      "process_anomaly",
                    ].includes(type),
                )
                .map(([type, label]) => (
                  <option key={type} value={type}>
                    {label}
                  </option>
                ))}
            </select>
          </label>
          {problem === "equipment_fault" && detail.observations?.length > 1 && (
            <label>
              Проверяемое оборудование
              <select
                aria-label="Проверяемое оборудование"
                value={String(observation.equipment_id)}
                onChange={(event) => setBinding(event.target.value)}
                disabled={saving}
              >
                {detail.observations.map((item) => (
                  <option key={item.equipment_id} value={item.equipment_id}>
                    {item.equipment_name || item.equipment_id || "Без привязки"}
                  </option>
                ))}
              </select>
            </label>
          )}
          <label>
            Комментарий
            <textarea
              aria-label="Комментарий эксперта"
              value={comment}
              onChange={(event) => setComment(event.target.value)}
              maxLength={4000}
              rows={3}
              disabled={saving}
            />
          </label>
          <div className="expert-review-actions">
            <button
              type="button"
              disabled={disabled || !problem}
              onClick={() => save()}
            >
              {saving ? "Сохранение…" : "Сохранить решение"}
            </button>
            <button
              type="button"
              disabled={saving}
              onClick={() => setDecision(null)}
            >
              Отмена
            </button>
          </div>
        </div>
      )}
      {saved && (
        <p className="expert-review-success" role="status">
          {capability?.demo
            ? "Тестовое решение сохранено."
            : "Решение сохранено в PostgreSQL."}
        </p>
      )}
      {error && (
        <p className="expert-review-error" role="alert">
          {error}
        </p>
      )}
    </section>
  );
}
