import { fetchParameterDetail } from "./api.js";
import { useLatestRequest } from "./useLatestRequest.js";
import { useCallback, useEffect, useRef, useState } from "react";

export function useParameterDetails({
  urlParams,
  dashboard,
  selectedTpp,
  selectedKa,
  selectedKey,
  asOf,
  clearSnapshotCache,
  clearFleetCache,
  loadDashboard,
  loadFleet,
}) {
  const [selectedName, setSelectedName] = useState(null);
  const [detail, setDetail] = useState(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState(null);
  const requestSlot = useLatestRequest();
  const selectionRef = useRef(selectedKey);
  selectionRef.current = selectedKey;

  const openParameter = useCallback(
    async (name, column) => {
      if (!name || !dashboard) return;
      if (column) {
        const parameter = Object.values(dashboard.parameters || {}).find(
          (item) => item.column === column,
        );
        name = parameter?.name || name;
      }
      const request = requestSlot.start();
      setSelectedName(name);
      setDetail(null);
      setDetailError(null);
      setDetailLoading(true);
      try {
        const payload = await fetchParameterDetail(
          selectedTpp,
          selectedKa,
          dashboard.overview?.asOf || asOf,
          name,
          request.signal,
        );
        if (request.isCurrent()) setDetail(payload);
      } catch (err) {
        if (err?.name !== "AbortError" && request.isCurrent())
          setDetailError(err?.message || "Ошибка загрузки параметра");
      } finally {
        if (request.finish()) setDetailLoading(false);
      }
    },
    [selectedTpp, selectedKa, asOf, dashboard, requestSlot],
  );

  const onReviewSaved = useCallback(
    async (review) => {
      clearSnapshotCache();
      if (selectionRef.current !== selectedKey) {
        clearFleetCache();
        return;
      }
      setDetail((current) => {
        if (
          !current?.observations?.some(
            (item) =>
              (review.sensor_id && item.sensor_id === review.sensor_id) ||
              item.observation_id === review.observation_id,
          )
        )
          return current;
        return {
          ...current,
          expertReview: review,
          alarmSuppressed: review.decision === "rejected",
          riskLevel:
            review.decision === "rejected"
              ? "N"
              : current.rawRiskLevel || current.riskLevel,
        };
      });
      void loadFleet({ revalidate: true });
      await loadDashboard({ silent: true });
    },
    [
      clearSnapshotCache,
      clearFleetCache,
      loadDashboard,
      loadFleet,
      selectedKey,
    ],
  );

  const closeModal = useCallback(() => {
    requestSlot.cancel();
    setSelectedName(null);
    setDetail(null);
    setDetailError(null);
    setDetailLoading(false);
  }, [requestSlot]);
  const initialParam = useRef(urlParams.get("param"));
  useEffect(() => {
    if (!dashboard || !initialParam.current) return;
    const name = initialParam.current;
    initialParam.current = null;
    void openParameter(name);
  }, [dashboard, openParameter]);
  useEffect(() => requestSlot.cancel, [requestSlot]);

  return {
    selectedName,
    detail,
    detailLoading,
    detailError,
    openParameter,
    closeModal,
    onReviewSaved,
  };
}
