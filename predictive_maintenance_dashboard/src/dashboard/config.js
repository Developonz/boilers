const ENV = (import.meta && import.meta.env) || {};

export const OTHER_DASHBOARD = {
  url: ENV.VITE_OTHER_DASHBOARD_URL || "#",
  label: ENV.VITE_OTHER_DASHBOARD_LABEL || "Другой дашборд",
};

export const DEFAULT_LEVEL_THRESHOLDS = { V: 1, B: 2, A: 3 };

function resolveApiBase() {
  if (typeof window !== "undefined" && window.location) {
    const { protocol } = window.location;
    if (protocol === "http:" || protocol === "https:") return "";
  }
  return "http://localhost:8000";
}

export const API_BASE =
  (import.meta && import.meta.env && import.meta.env.VITE_API_BASE) ||
  resolveApiBase();
