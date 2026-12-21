import Icon from "./Icon";
import React, { useEffect, useRef, useState } from "react";

function toInputValue(iso) {
  return iso ? String(iso).replace(" ", "T").slice(0, 16) : "";
}

export function AsOfFilter({ value, effective, range, onChange }) {
  const min = toInputValue(range?.minAsOf || range?.start);
  const max = toInputValue(range?.end);
  const clamp = (moment) => {
    if (!moment) return "";
    if (min && moment < min) return min;
    if (max && moment > max) return max;
    return moment;
  };
  const shown = clamp(toInputValue(effective || value));
  const [draft, setDraft] = useState(shown);
  const pending = useRef(null);
  const editing = useRef(false);
  const modified = useRef(false);
  useEffect(() => {
    if (!editing.current || !modified.current) setDraft(shown);
  }, [shown]);
  useEffect(() => () => window.clearTimeout(pending.current), []);
  const commit = (selected) => {
    window.clearTimeout(pending.current);
    modified.current = false;
    if (selected !== value) onChange(selected);
  };
  const shifted = (delta) => {
    const base = clamp(draft || shown);
    const time = Date.parse(`${base}:00Z`);
    if (!Number.isFinite(time)) return null;
    const next = new Date(time + delta * 3600000).toISOString().slice(0, 16);
    return clamp(next) === next ? next : null;
  };
  const previous = shifted(-1);
  const next = shifted(1);
  const move = (selected) => {
    if (selected) {
      setDraft(selected);
      commit(selected);
    }
  };
  return (
    <div className="asof-filter">
      <label>
        <span>Момент оценки</span>
        <span className="date-input-wrap">
          <Icon name="calendar" size={15} />
          <input
            aria-label="Дата и время оценки"
            type="datetime-local"
            step="3600"
            value={draft}
            min={min}
            max={max}
            onFocus={() => {
              editing.current = true;
            }}
            onChange={(event) => {
              const input = event.currentTarget;
              setDraft(input.value);
              modified.current = true;
              window.clearTimeout(pending.current);
              if (input.value && input.validity.valid) {
                const selected = input.value;
                pending.current = window.setTimeout(
                  () => commit(selected),
                  500,
                );
              }
            }}
            onBlur={(event) => {
              editing.current = false;
              const input = event.currentTarget;
              if (modified.current && input.value && input.validity.valid) commit(input.value);
              else if (modified.current) {
                modified.current = false;
                setDraft(shown);
              }
            }}
            onKeyDown={(event) => {
              if (event.key === "Enter") {
                event.preventDefault();
                const input = event.currentTarget;
                if (modified.current && input.value && input.validity.valid) commit(input.value);
              }
            }}
          />
        </span>
      </label>
      <div className="hour-step">
        <button
          type="button"
          title="На час раньше"
          aria-label="На час раньше"
          disabled={!previous}
          onClick={() => move(previous)}
        >
          <Icon name="back" size={15} />
        </button>
        <button
          type="button"
          title="На час позже"
          aria-label="На час позже"
          disabled={!next}
          onClick={() => move(next)}
        >
          <Icon name="chevron" size={15} />
        </button>
      </div>
      <button
        className={`latest-button ${!value ? "active" : ""}`}
        type="button"
        onClick={() => {
          setDraft(max || shown);
          commit("");
        }}
      >
        <span className="live-dot" />
        Последние данные
      </button>
    </div>
  );
}
