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

export async function fetchProgress(url, signal) {
  for (let retry = 0; ; retry++) {
    const deadline = AbortSignal.timeout?.(30000);
    const requestSignal = signal && deadline ? AbortSignal.any?.([signal, deadline]) || signal : signal || deadline;
    let response;
    try {
      response = await authFetch(url, { cache: "no-store", signal: requestSignal });
    } catch (error) {
      if (!signal?.aborted && deadline?.aborted) {
        throw new Error("Сервер не ответил за 30 секунд");
      }
      throw error;
    }
    const seconds = Number(response.headers.get("Retry-After"));
    if (![429, 503].includes(response.status) || seconds <= 0 || !Number.isFinite(seconds) || retry >= 2) {
      return response;
    }
    await waitForCalculation(Math.min(seconds, 5) * 1000, signal);
  }
}

export async function fetchCalculation(
  url,
  { base, signal, onProgress, errorMessage },
) {
  let next = url;
  let restarted = false;
  for (;;) {
    const response = await fetchProgress(next, signal);
    if (response.status === 410 && next !== url && !restarted) {
      restarted = true;
      next = url;
      continue;
    }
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
