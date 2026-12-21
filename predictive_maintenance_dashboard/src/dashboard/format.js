export function isNum(value) {
  return (
    value !== null &&
    value !== undefined &&
    value !== "" &&
    Number.isFinite(Number(value))
  );
}

const numberFormats = new Map();

const dateTimeFormat = new Intl.DateTimeFormat("ru-RU", {
  day: "2-digit",
  month: "2-digit",
  year: "numeric",
  hour: "2-digit",
  minute: "2-digit",
});

const timeFormat = new Intl.DateTimeFormat("ru-RU", {
  hour: "2-digit",
  minute: "2-digit",
});

export const parameterOrder = new Intl.Collator("ru");

export function formatValue(value, digits = 2) {
  if (value === null || value === undefined || value === "") return "--";
  if (!isNum(value)) return String(value);
  const num = Number(value);
  const minimumFractionDigits = Math.abs(num) >= 10000 ? 0 : digits;
  const key = `${minimumFractionDigits}:${digits}`;
  if (!numberFormats.has(key)) {
    numberFormats.set(
      key,
      new Intl.NumberFormat("ru-RU", {
        minimumFractionDigits,
        maximumFractionDigits: digits,
      }),
    );
  }
  return numberFormats.get(key).format(num);
}

export function formatSigned(value, digits = 2) {
  if (!isNum(value)) return "--";
  const num = Number(value);
  return `${num > 0 ? "+" : ""}${formatValue(num, digits)}`;
}

export function formatPercent(value, digits = 1) {
  if (!isNum(value)) return "--";
  return `${formatSigned(value, digits)} %`;
}

export function formatDateTime(iso) {
  if (!iso) return "--";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return String(iso);
  return dateTimeFormat.format(date);
}

export function formatTime(iso) {
  if (!iso) return "--";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return String(iso);
  return timeFormat.format(date);
}

export function trendClass(direction) {
  if (direction === "increasing") return "trend-up";
  if (direction === "decreasing") return "trend-down";
  return "trend-flat";
}

export function formatRatio(value, digits = 2) {
  return isNum(value) ? `×${formatValue(value, digits)}` : "—";
}
