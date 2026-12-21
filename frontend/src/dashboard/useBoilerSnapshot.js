import { fetchBoilerSnapshot, fetchDateRange } from "./api.js";
import { dashboardCacheKey, isFreshDashboard } from "./snapshotCache.js";
import { useLatestRequest } from "./useLatestRequest.js";
import { useCallback, useEffect, useRef, useState } from "react";

export function useBoilerSnapshot({
  selectedTpp,
  selectedKa,
  asOf,
  selectionLoading,
}) {
  const [dashboardEntry, setDashboardEntry] = useState(null);
  const [sourceRanges, setSourceRanges] = useState({});
  const [sourceState, setSourceState] = useState(null);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState(null);
  const requestSlot = useLatestRequest();
  const dashboardCacheRef = useRef(new Map());
  const [calculationProgress, setCalculationProgress] = useState(null);
  const [calculationClientId] = useState(
    () =>
      globalThis.crypto?.randomUUID?.() ||
      `${Date.now()}-${Math.random().toString(36).slice(2)}`,
  );
  const selectedKey = dashboardCacheKey(selectedTpp, selectedKa, asOf);
  const selectedScope = `${selectedTpp}:${selectedKa}`;
  const dashboard =
    dashboardEntry?.key === selectedKey ? dashboardEntry.payload : null;
  const previousDashboard =
    !error && dashboardEntry?.scope === selectedScope
      ? dashboardEntry.payload
      : null;
  const visibleDashboard = dashboard || previousDashboard;
  const changingDate = Boolean(!dashboard && previousDashboard);

  const prepareDashboardSelection = useCallback(
    (tppId, kaId) => {
      requestSlot.cancel();
      const cached = dashboardCacheRef.current.get(
        dashboardCacheKey(tppId, kaId, asOf),
      );
      setDashboardEntry(cached || null);
      setLoading(!cached);
      setRefreshing(false);
      setCalculationProgress(null);
      setError(null);
    },
    [asOf, requestSlot],
  );

  useEffect(() => {
    if (
      selectionLoading ||
      !selectedTpp ||
      !selectedKa ||
      isFreshDashboard(dashboardCacheRef.current.get(selectedKey), asOf)
    )
      return undefined;
    const controller = new AbortController();
    const scope = `${selectedTpp}:${selectedKa}`;
    fetchDateRange(selectedTpp, selectedKa, asOf, controller.signal)
      .then((result) => {
        if (!controller.signal.aborted && result?.dataRange) {
          setSourceRanges((previous) => ({
            ...previous,
            [scope]: result.dataRange,
          }));
          setSourceState({ key: selectedKey, payload: result });
        }
      })
      .catch(() => {}); // Manual date entry remains available if metadata cannot be read.
    return () => controller.abort();
  }, [selectedTpp, selectedKa, asOf, selectedKey, selectionLoading]);

  const loadDashboard = useCallback(
    async ({ silent = false, force = false } = {}) => {
      if (!selectedTpp || !selectedKa) return;
      const cached = dashboardCacheRef.current.get(
        dashboardCacheKey(selectedTpp, selectedKa, asOf),
      );
      if (cached) setDashboardEntry(cached);
      if (!force && isFreshDashboard(cached, asOf)) {
        requestSlot.cancel();
        setError(null);
        setLoading(false);
        setRefreshing(false);
        setCalculationProgress(null);
        return;
      }
      const request = requestSlot.start();
      setCalculationProgress(null);
      setError(null);
      setRefreshing(Boolean(silent || force));
      setLoading(!cached);
      try {
        const payload = await fetchBoilerSnapshot(
          selectedTpp,
          selectedKa,
          asOf,
          {
            clientId: calculationClientId,
            id: request.id,
            signal: request.signal,
            refresh: force,
            onProgress: (progress) => {
              if (request.isCurrent()) {
                setCalculationProgress(progress);
                if (cached) setRefreshing(true);
              }
            },
          },
        );
        if (request.isCurrent()) {
          const entry = {
            key: selectedKey,
            scope: selectedScope,
            payload,
            cachedAt: Date.now(),
          };
          const cache = dashboardCacheRef.current;
          cache.delete(selectedKey);
          cache.set(selectedKey, entry);
          if (cache.size > 48) cache.delete(cache.keys().next().value);
          setDashboardEntry(entry);
          setError(null);
        }
      } catch (err) {
        if (err?.name !== "AbortError" && request.isCurrent())
          setError(err?.message || "Не удалось загрузить данные дашборда");
      } finally {
        if (request.finish()) {
          setLoading(false);
          setRefreshing(false);
          setCalculationProgress(null);
        }
      }
    },
    [
      selectedTpp,
      selectedKa,
      asOf,
      selectedKey,
      selectedScope,
      calculationClientId,
      requestSlot,
    ],
  );

  useEffect(() => {
    if (!selectionLoading && selectedTpp && selectedKa) void loadDashboard();
    return requestSlot.cancel;
  }, [selectedTpp, selectedKa, selectionLoading, loadDashboard, requestSlot]);

  const clearSnapshotCache = useCallback(
    () => dashboardCacheRef.current.clear(),
    [],
  );
  const cachedBoiler = (tppId, kaId) => {
    const entry = dashboardCacheRef.current.get(dashboardCacheKey(tppId, kaId, asOf));
    return isFreshDashboard(entry, asOf) ? entry.payload : null;
  };

  return {
    dashboard,
    previousDashboard,
    visibleDashboard,
    changingDate,
    selectedKey,
    sourceRanges,
    sourceState,
    loading,
    refreshing,
    error,
    calculationProgress,
    prepareDashboardSelection,
    loadDashboard,
    clearSnapshotCache,
    cachedBoiler,
  };
}
