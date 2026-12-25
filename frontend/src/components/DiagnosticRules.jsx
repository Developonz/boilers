import React, { useEffect, useMemo, useState } from "react";
import { fetchDiagnostics } from "../dashboard/api.js";
import { formatValue } from "../dashboard/format.js";
import "../styles/diagnostics.css";

const labels = {
  hit: "Есть отклонение",
  clear: "Без превышений",
  partial: "Проверено частично",
  unknown: "Нет расчёта",
  paused: "Вне работы",
};
const deviation = (p) =>
  p?.model?.evaluated &&
  !p.alarmSuppressed &&
  ["A", "B", "V"].includes(p.riskLevel);
const fmt = (x) => (x == null ? "—" : formatValue(x, 2));

// AAKR facts are rounded to four decimal places and readings to six.
function comparable(p, channel) {
  return (
    p?.model?.evaluated &&
    !p.alarmSuppressed &&
    channel?.value != null &&
    p.model.fact != null &&
    Math.abs(p.model.fact - channel.value) <= 0.000051
  );
}

function connect(rule, channels, byColumn, working) {
  const tags = [...new Set(rule.branches.flatMap((b) => b.items))];
  const parameter = (tag) => byColumn.get(channels[tag]?.column);
  const parameters = tags.map(parameter).filter(Boolean);
  const state = working ? rule.state : "paused";
  const compared =
    state === "hit"
      ? [...new Set(rule.branches.flatMap((b) => b.evidence))]
      : tags;
  const assessed = compared
    .filter((tag) => working && comparable(parameter(tag), channels[tag]))
    .map(parameter);
  const deviations = assessed.filter(deviation);
  const joint = state === "hit" && deviations.length > 0;
  const label = joint ? "Совпало с ААКР" : labels[state];
  const rank = joint
    ? 0
    : state === "hit"
      ? 1
      : deviations.length
        ? 2
        : state === "clear"
          ? 3
          : 4;
  return {
    ...rule,
    state,
    joint,
    streak: Math.max(0, ...rule.branches.map((b) => b.streak)),
    label,
    rank,
    tags,
    parameters,
    assessed,
    deviations,
  };
}

export function useDiagnostics(overview, parameters, calculation) {
  const { tppId, kaId, asOf, operatingState } = overview || {};
  const [result, setResult] = useState(null);
  const [attempt, retry] = useState(0);
  const key = JSON.stringify([tppId, kaId, asOf, calculation, attempt]);
  useEffect(() => {
    if (!tppId || !kaId || !asOf) return;
    const controller = new AbortController();
    fetchDiagnostics(tppId, kaId, asOf, controller.signal)
      .then((data) => {
        if (!controller.signal.aborted) setResult({ key, data });
      })
      .catch((error) => {
        if (!controller.signal.aborted)
          setResult({ key, error: error.message });
      });
    return () => controller.abort();
  }, [key, tppId, kaId, asOf]);
  const current = result?.key === key ? result : null;
  useEffect(() => {
    if (!current?.data?.notice && !current?.error) return;
    const timer = setTimeout(() => retry((n) => n + 1), 60000);
    return () => clearTimeout(timer);
  }, [current]);
  return useMemo(() => {
    const channels = current?.data?.channels || {};
    const byColumn = new Map(
      parameters.filter((p) => p.column).map((p) => [p.column, p]),
    );
    const rules = (current?.data?.rules || [])
      .map((r) => connect(r, channels, byColumn, operatingState === "working"))
      .sort((a, b) => a.rank - b.rank);
    return {
      rules,
      channels,
      byColumn,
      notice: current?.data?.notice,
      loading: !current,
      error: current?.error,
      retry: () => retry((n) => n + 1),
      count:
        current?.data &&
        operatingState === "working" &&
        rules.some((r) => r.state !== "unknown")
          ? rules.filter((r) => r.state === "hit").length
          : undefined,
    };
  }, [current, parameters, operatingState]);
}

function Branch({ branch: b, data, openParameter }) {
  const counts = [24, 72, 168].map((h) => {
    const values = b.history.slice(-h);
    return (
      values.split("1").length - 1 + "/" + values.replaceAll("?", "").length
    );
  });
  return (
    <section className="diag-branch">
      <strong>
        {b.hit == null
          ? "Недоступно"
          : b.hit
            ? "Условие выполнено"
            : "Условие не выполнено"}
      </strong>
      <span> · в исходнике {b.timing}</span>
      <code>{b.formula}</code>
      {b.checks.length > 0 && (
        <p>
          {b.checks
            .map(
              (c) =>
                fmt(c.left) +
                " " +
                c.op +
                " " +
                fmt(c.right) +
                (c.margin > 0 ? " (+" + fmt(c.margin) + ")" : "") +
                (c.change24 == null
                  ? ""
                  : " · Δ в сторону нарушения за сутки " + fmt(c.change24)),
            )
            .join("   ·   ")}
        </p>
      )}
      {b.issues.length > 0 && (
        <p className="diag-note">{b.issues.join(" · ")}</p>
      )}
      {b.history.match(/[01]/) && (
        <>
          <p>
            Подряд {b.streak === 168 ? "≥168" : b.streak} ч · за 24 / 72 / 168 ч
            — {counts.join(" · ")} (отклонения / проверено)
          </p>
          <div className="diag-strip" aria-label="Последние 168 часов">
            {[...b.history].map((v, i) => (
              <i
                key={i}
                data-v={v}
                title={
                  b.history.length -
                  1 -
                  i +
                  " ч назад · " +
                  { "?": "нет расчёта", 0: "без отклонения", 1: "отклонение" }[
                    v
                  ]
                }
              />
            ))}
          </div>
        </>
      )}
      {b.items.map((tag) => {
        const channel = data.channels[tag];
        const p = data.byColumn.get(channel?.column);
        return (
          <button
            key={tag}
            className="diag-channel"
            disabled={!p}
            onClick={() => openParameter(p.name)}
          >
            <span>
              {p?.name || channel?.column || tag}
              <small>
                {tag} · {p?.equipment?.map((e) => e.name).join(", ")}
              </small>
            </span>
            <span>
              Факт {fmt(channel?.value)} {p?.unit}
            </span>
            <span
              className={
                comparable(p, channel) && deviation(p) ? "diag-note" : ""
              }
            >
              {comparable(p, channel)
                ? "ААКР " +
                  fmt(p.model.expected ?? (p.model.deviation == null ? null : p.model.fact - p.model.deviation)) +
                  " · Δ " +
                  fmt(p.model.deviation) +
                  " · ×" +
                  fmt(p.riskScore)
                : p?.model?.evaluated && !p.alarmSuppressed
                  ? "Факт ААКР отличается"
                  : "ААКР без оценки"}
            </span>
          </button>
        );
      })}
    </section>
  );
}

export function DiagnosticRules({ data, compact, showAll, openParameter }) {
  const [opened, setOpened] = useState({});
  const [filter, setFilter] = useState("all");
  const [search, setSearch] = useState("");
  const rows = data.rules.filter((r) =>
    compact
      ? r.state === "hit"
      : (filter === "all" ||
          (filter === "joint"
            ? r.joint
            : filter === "model"
              ? r.deviations.length > 0
              : filter === r.state)) &&
        [r.id, r.event, ...r.tags, ...r.parameters.map((p) => p.name)]
          .join(" ")
          .toLowerCase()
          .includes(search.trim().toLowerCase()),
  );
  const paused = data.rules[0]?.state === "paused";
  const known = data.rules.filter((r) =>
    ["hit", "clear", "partial"].includes(r.state),
  ).length;
  return (
    <section className="panel diag-panel">
      <div className="diag-head">
        <h3>
          {compact ? "Возможные причины отклонений" : "Диагностические правила"}
        </h3>
        {compact && (
          <button className="text-button" onClick={showAll}>
            Все правила →
          </button>
        )}
        {!compact && (
          <>
            <input
              placeholder="Правило, ItemID или датчик"
              aria-label="Поиск правила"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
            <select
              aria-label="Фильтр правил"
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
            >
              <option value="all">Все правила</option>
              <option value="joint">Совпало с ААКР</option>
              <option value="model">Есть отклонение ААКР</option>
              {Object.entries(labels).map(([id, name]) => (
                <option key={id} value={id}>
                  {name}
                </option>
              ))}
            </select>
          </>
        )}
      </div>
      {data.loading ? (
        <p>Загрузка диагностики…</p>
      ) : data.error ? (
        <p>
          {data.error}{" "}
          <button className="text-button" onClick={data.retry}>
            Повторить
          </button>
        </p>
      ) : (
        <>
          {data.notice && (
            <p className="diag-note">
              {data.notice}{" "}
              <button className="text-button" onClick={data.retry}>
                Обновить
              </button>
            </p>
          )}
          {paused ? (
            <p>Рабочий режим не подтверждён. Оценка приостановлена.</p>
          ) : (
            data.rules.length > 0 && (
              <p>
                Гипотезы по часовым данным · проверено хотя бы частично {known}{" "}
                из {data.rules.length} · совпало с ААКР{" "}
                {data.rules.filter((r) => r.joint).length}. Выдержка внутри часа
                не проверяется. КОС не меняется.
              </p>
            )
          )}
          {!compact && (
            <p>
              Показаны гипотезы по часовым значениям. Минутная выдержка и
              дополнительные режимные ограничения требуют проверки. Для z
              используются предыдущие 168 ч, минимум 120 значений. На ленте
              слева направо идут 7 суток, оранжевым отмечено отклонение, серым —
              нет расчёта.
            </p>
          )}
          {!rows.length && !paused && known > 0 && (
            <p>
              {compact
                ? "Среди проверенных условий превышений нет."
                : "Нет правил по фильтру."}
            </p>
          )}
          {rows.slice(0, compact ? 3 : undefined).map((r) => (
            <details
              key={r.id}
              className="diag-rule"
              onToggle={(e) => {
                const open = e.currentTarget.open;
                setOpened((prev) => ({ ...prev, [r.id]: open }));
              }}
            >
              <summary>
                <span>
                  {r.id} · {r.event}
                  {r.state === "hit" && (
                    <small>
                      {" "}
                      · {r.streak >= 168 ? "≥168" : r.streak} ч подряд
                    </small>
                  )}
                </span>
                <b className={r.state === "hit" ? "diag-note" : ""}>
                  {r.label}
                  {r.partial && r.state === "hit" ? " · частично" : ""}
                </b>
                <small>
                  {r.assessed.length > 0 && !paused
                    ? "Отклонения ААКР " +
                      r.deviations.length +
                      "/" +
                      r.assessed.length
                    : "ААКР без оценки"}
                </small>
              </summary>
              <p>{r.calculation}</p>
              <p>
                {r.source} · {r.status} · {r.restrictions}
              </p>
              {r.notes && <p>{r.notes}</p>}
              {r.reason && <p className="diag-note">{r.reason}</p>}
              {opened[r.id] &&
                !paused &&
                !r.reason &&
                [...r.branches]
                  .sort((a, b) => Number(b.hit) - Number(a.hit))
                  .map((b, i) => (
                    <Branch
                      key={i}
                      branch={b}
                      data={data}
                      openParameter={openParameter}
                    />
                  ))}
              {r.action && <p>Из справочника · {r.action}</p>}
            </details>
          ))}
        </>
      )}
    </section>
  );
}
