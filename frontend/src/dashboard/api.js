import { fetchCalculation, fetchProgress } from "../lib/calculations";
import { API_BASE } from "./config.js";

export async function apiError(response) {
  try {
    const payload = await response.json();
    if (payload?.detail) return String(payload.detail);
    if (payload?.error) return String(payload.error);
  } catch {
    // Ответ мог быть не JSON.
  }
  return `Сервер вернул код ${response.status}`;
}

function scopeQuery(tppId, kaId, at) {
  const query = new URLSearchParams({ tpp_id: tppId, ka_id: kaId });
  if (at) query.set("at", at);
  return query;
}

async function getJson(path, signal, errorMessage = apiError) {
  const response = await fetchProgress(`${API_BASE}${path}`, signal);
  if (!response.ok) throw new Error(await errorMessage(response));
  return response.json();
}

export function fetchDiagnostics(tppId, kaId, at, signal) {
  return getJson(`/api/diagnostics?${scopeQuery(tppId, kaId, at)}`, signal);
}

export async function fetchBoilerSnapshot(
  tppId,
  kaId,
  at,
  { clientId, id, signal, refresh, onProgress },
) {
  const query = scopeQuery(tppId, kaId, at);
  query.set("progressive", "true");
  query.set("include_fleet", "false");
  query.set("client_id", clientId);
  query.set("focus_seq", String(id));
  if (refresh) query.set("refresh", "true");
  return fetchCalculation(`${API_BASE}/api/dashboard?${query}`, {
    base: API_BASE,
    signal,
    onProgress,
    errorMessage: apiError,
  });
}

export async function fetchFleetPage(
  tppId,
  kaId,
  at,
  { runId, refresh, signal },
) {
  const query = scopeQuery(tppId, kaId, at);
  query.set("progressive", "true");
  if (runId) query.set("run_id", runId);
  if (refresh && !runId) query.set("refresh", "true");
  const response = await fetchProgress(
    `${API_BASE}/api/fleet-overview?${query}`,
    signal,
  );
  if (!response.ok) throw new Error(await apiError(response));
  return response.json();
}

export function fetchDateRange(tppId, kaId, at, signal) {
  return getJson(`/api/data-range?${scopeQuery(tppId, kaId, at)}`, signal);
}

export function fetchStations(signal) {
  return getJson("/api/tpps", signal);
}

export function fetchStationBoilers(tppId, signal) {
  return getJson(`/api/tpps/${encodeURIComponent(tppId)}/kas`, signal);
}

export function fetchParameterDetail(tppId, kaId, at, name, signal) {
  const path = `/api/parameter/${encodeURIComponent(name)}?${scopeQuery(tppId, kaId, at)}`;
  return getJson(path, signal, (response) =>
    response.status === 404
      ? `Параметр «${name}» не найден в данных`
      : `Сервер вернул код ${response.status}`,
  );
}
