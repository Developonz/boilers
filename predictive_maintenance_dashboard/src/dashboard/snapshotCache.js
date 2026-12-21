export function dashboardCacheKey(tppId, kaId, asOf) {
  return `${tppId}:${kaId}:${asOf || "end"}`;
}

export function isFresh(entry, asOf) {
  return entry && Date.now() - entry.cachedAt < (asOf ? 60_000 : 15_000);
}

export function isFreshDashboard(entry, asOf) {
  return (
    isFresh(entry, asOf) &&
    entry.payload.storage?.status !== "unavailable" &&
    !["error", "unavailable"].includes(entry.payload.classifier?.status)
  );
}
