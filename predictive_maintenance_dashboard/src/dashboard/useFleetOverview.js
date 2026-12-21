import { waitForCalculation } from "../lib/calculations";
import { fetchFleetPage } from "./api.js";
import { isFresh } from "./snapshotCache.js";
import { useLatestRequest } from "./useLatestRequest.js";
import { useCallback, useEffect, useRef, useState } from "react";

export function useFleetOverview({
  selectedTpp,
  selectedKa,
  asOf,
  selectedKey,
  selectionLoading,
  dashboard,
  error,
  activeTab,
}) {
  const [fleetEntry, setFleetEntry] = useState(null);
  const [fleetLoading, setFleetLoading] = useState(true);
  const [fleetError, setFleetError] = useState(null);
  const requestSlot = useLatestRequest();
  const fleetRef = useRef(null);
  const fleet = fleetEntry?.at === asOf ? fleetEntry.payload : null;
  const selectionRef = useRef({});
  selectionRef.current = { tppId: selectedTpp, kaId: selectedKa };

  const loadFleet = useCallback(
    async ({ force = false, revalidate = false } = {}) => {
      const { tppId, kaId } = selectionRef.current;
      if (!tppId || !kaId) return;
      if (
        !force &&
        !revalidate &&
        (requestSlot.isPending() ||
          (fleetRef.current?.at === asOf &&
            fleetRef.current.complete &&
            isFresh(fleetRef.current, asOf)))
      )
        return;
      const request = requestSlot.start();
      setFleetLoading(true);
      setFleetError(null);
      try {
        let runId = null;
        for (;;) {
          const payload = await fetchFleetPage(tppId, kaId, asOf, {
            runId,
            refresh: force,
            signal: request.signal,
          });
          if (!request.isCurrent()) return;
          const progress = payload.calculation;
          const complete = !progress || progress.complete;
          const reusable = complete && !progress?.failed && !progress?.cancelled;
          const entry = { at: asOf, payload, complete: reusable, cachedAt: Date.now() };
          fleetRef.current = entry;
          setFleetEntry(entry);
          if (complete) break;
          runId = progress.id;
          await waitForCalculation(
            Math.max(500, Math.min(5000, progress.pollAfterMs || 1500)),
            request.signal,
          );
        }
      } catch (err) {
        if (err?.name !== "AbortError" && request.isCurrent())
          setFleetError(
            err?.message || "Не удалось загрузить сводку по станциям",
          );
      } finally {
        if (request.finish()) setFleetLoading(false);
      }
    },
    [asOf, requestSlot],
  );

  const canLoadFleet = Boolean(dashboard || error) && !selectionLoading;
  const fleetTabActive = activeTab === "fleet";
  useEffect(() => {
    if (canLoadFleet) void loadFleet();
  }, [loadFleet, canLoadFleet, selectedKey, fleetTabActive]);
  useEffect(() => {
    setFleetLoading(true);
    setFleetError(null);
    return requestSlot.cancel;
  }, [asOf, requestSlot]);
  const clearFleetCache = useCallback(() => {
    fleetRef.current = null;
  }, []);

  return { fleet, fleetLoading, fleetError, loadFleet, clearFleetCache };
}
