export function buildBoilerCards({
  units,
  fleet,
  tppId,
  kaId,
  dashboard,
  preliminaryState,
  overview,
  healthScore,
  calculationProgress,
  loading,
  cachedBoiler,
  fleetLoading,
  fleetError,
}) {
  const fleetUnits = fleet?.stations?.find((station) => station.id === tppId)?.units;
  const byId = new Map(fleetUnits?.map((unit) => [unit.id, unit]));

  return units.map((unit) => {
    const source = byId.get(unit.id);
    const ready = source?.calculationStatus === "ready" || source?.dataAvailable === true;
    const cached = ready ? null : cachedBoiler(tppId, unit.id);
    const known = ready ? { ...source, calculationStatus: "ready" }
      : cached ? {
      ...unit,
      ...cached.unit,
      healthScore: cached.summary?.healthScore ?? cached.unit?.healthScore,
      calculationStatus: "ready",
    }
      : source || {
        id: unit.id,
        name: unit.name,
        description: unit.description,
        calculationStatus: fleetError ? "failed" : fleetLoading ? "loading" : null,
        dataError: fleetError,
      };
    if (unit.id !== kaId) return known;

    if (!dashboard) {
      return {
        ...known,
        ...preliminaryState,
        calculationStatus:
          calculationProgress?.status ||
          (loading ? "running" : known.calculationStatus),
      };
    }
    return {
      ...known,
      ...overview,
      id: unit.id,
      name: unit.name,
      description: unit.description,
      calculationStatus: "ready",
      steamOutputTph:
        overview && "steamOutputTph" in overview
          ? overview.steamOutputTph
          : known.steamOutputTph,
      healthScore,
    };
  });
}
