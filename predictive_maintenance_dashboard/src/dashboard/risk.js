import { DEFAULT_LEVEL_THRESHOLDS } from "./config.js";

const RISK_INFO = {
  A: {
    label: "А",
    name: "критический",
    className: "risk-a",
    barClass: "bar-a",
  },
  B: { label: "Б", name: "высокий", className: "risk-b", barClass: "bar-b" },
  V: { label: "В", name: "значимый", className: "risk-v", barClass: "bar-v" },
  G: { label: "Г", name: "норма", className: "risk-g", barClass: "bar-g" },
  N: { label: "—", name: "нет оценки", className: "risk-n", barClass: "bar-n" },
};

export const RISK_LEVELS = ["A", "B", "V", "G", "N"];

export const ALERT_LEVELS = ["A", "B", "V"];

export const SORT_OPTIONS = [
  { value: "risk", label: "По отклонению" },
  { value: "name", label: "По названию" },
  { value: "category", label: "По категории" },
];

export function riskOf(level) {
  return RISK_INFO[level] || RISK_INFO.N;
}

export function levelRange(level, thresholds) {
  const t = { ...DEFAULT_LEVEL_THRESHOLDS, ...(thresholds || {}) };
  const f = (x) => String(x).replace(".", ",");
  if (level === "A") return `≥ ${f(t.A)}`;
  if (level === "B") return `${f(t.B)}–${f(t.A)}`;
  if (level === "V") return `${f(t.V)}–${f(t.B)}`;
  if (level === "G") return `< ${f(t.V)}`;
  return "нет оценки";
}
