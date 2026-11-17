import { authFetch } from "./auth";

export function waitForCalculation(ms, signal) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted)
      return reject(new DOMException("Aborted", "AbortError"));
    const finish = () => {
      signal?.removeEventListener("abort", abort);
      resolve();
    };
    const timer = window.setTimeout(finish, ms);
    const abort = () => {
      window.clearTimeout(timer);
      signal?.removeEventListener("abort", abort);
      reject(new DOMException("Aborted", "AbortError"));
    };
    signal?.addEventListener("abort", abort, { once: true });
  });
}

export async function fetchCalculation(
  url,
  { base, signal, onProgress, errorMessage },
) {
  let next = url;
  for (;;) {
    const response = await authFetch(next, { cache: "no-store", signal });
    if (!response.ok) throw new Error(await errorMessage(response));
    const payload = await response.json();
    if (response.status !== 202) return payload;
    const task = payload.calculation;
    if (!task?.id) throw new Error("Сервер не вернул номер расчёта");
    onProgress?.(task);
    await waitForCalculation(
      Math.max(300, Math.min(5000, task.pollAfterMs || 1000)),
      signal,
    );
    const query = task.fleetId
      ? `?${new URLSearchParams({ fleet_id: task.fleetId })}`
      : "";
    next = `${base}/api/calculations/${encodeURIComponent(task.id)}${query}`;
  }
}
