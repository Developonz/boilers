import { fetchStationBoilers, fetchStations } from "./api.js";
import { useEffect, useRef, useState } from "react";

export function useBoilerSelection(urlParams) {
  const [tpps, setTpps] = useState([]);
  const [availableKas, setAvailableKas] = useState([]);
  const [selectedTpp, setSelectedTpp] = useState(
    () => urlParams.get("tpp") || "",
  );
  const [selectedKa, setSelectedKa] = useState(() => urlParams.get("ka") || "");
  const [selectionLoading, setSelectionLoading] = useState(true);
  const kasByStation = useRef(new Map());
  const [selectionError, setSelectionError] = useState(null);

  useEffect(() => {
    const controller = new AbortController();
    const loadTpps = async () => {
      try {
        const payload = await fetchStations(controller.signal);
        const list = Array.isArray(payload.tpps) ? payload.tpps : [];
        if (controller.signal.aborted) return;
        setTpps(list);
        setSelectedTpp((current) =>
          list.some((tpp) => tpp.id === current) ? current : list[0]?.id || "",
        );
        if (!list.length) setSelectionLoading(false);
      } catch (err) {
        if (!controller.signal.aborted) {
          setSelectionError(err?.message || "Не удалось загрузить список ТЭЦ");
          setSelectionLoading(false);
        }
      }
    };
    loadTpps();
    return () => controller.abort();
  }, []);

  useEffect(() => {
    if (!selectedTpp) return undefined;
    const cached = kasByStation.current.get(selectedTpp);
    if (cached) {
      setAvailableKas(cached);
      setSelectedKa((current) =>
        cached.some((ka) => ka.id === current) ? current : cached[0]?.id || "",
      );
      setSelectionLoading(false);
      return undefined;
    }
    const controller = new AbortController();
    setSelectionLoading(true);
    const loadKas = async () => {
      try {
        const payload = await fetchStationBoilers(
          selectedTpp,
          controller.signal,
        );
        const list = Array.isArray(payload.kas) ? payload.kas : [];
        if (controller.signal.aborted) return;
        kasByStation.current.set(selectedTpp, list);
        setAvailableKas(list);
        setSelectedKa((current) =>
          list.some((ka) => ka.id === current) ? current : list[0]?.id || "",
        );
        setSelectionError(null);
      } catch (err) {
        if (!controller.signal.aborted)
          setSelectionError(
            err?.message || "Не удалось загрузить список котлоагрегатов",
          );
      } finally {
        if (!controller.signal.aborted) setSelectionLoading(false);
      }
    };
    loadKas();
    return () => controller.abort();
  }, [selectedTpp]);

  return {
    tpps,
    availableKas,
    selectedTpp,
    selectedKa,
    selectionLoading,
    selectionError,
    setSelectionError,
    setSelectedTpp,
    setSelectedKa,
    setAvailableKas,
    setSelectionLoading,
  };
}
