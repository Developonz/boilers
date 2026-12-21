import { parameterOrder } from "./format.js";
import { useCallback, useDeferredValue, useMemo, useState } from "react";

export function useParameterFilters({
  urlParams,
  activeTab,
  setActiveTab,
  allParameters,
}) {
  const [search, setSearch] = useState(() => urlParams.get("search") || "");
  const [categoryFilter, setCategoryFilter] = useState(
    () => urlParams.get("category") || "all",
  );
  const [trendFilter, setTrendFilter] = useState(() =>
    ["increasing", "decreasing", "stable"].includes(urlParams.get("trend"))
      ? urlParams.get("trend")
      : "all",
  );
  const [riskFilter, setRiskFilter] = useState(
    () => urlParams.get("risk") || "all",
  );
  const [sortKey, setSortKey] = useState("risk");
  const [sortDirection, setSortDirection] = useState("desc");
  const [parameterView, setParameterView] = useState("table");
  const [alertFilter, setAlertFilter] = useState("all");

  const riskCounts = useMemo(
    () =>
      allParameters.reduce(
        (counts, p) => {
          counts[p.riskLevel || "N"] = (counts[p.riskLevel || "N"] || 0) + 1;
          return counts;
        },
        { A: 0, B: 0, V: 0, G: 0, N: 0 },
      ),
    [allParameters],
  );

  const deferredSearch = useDeferredValue(search);
  const showParameters = activeTab === "parameters";
  const filteredParameters = useMemo(() => {
    if (!showParameters) return [];
    const query = deferredSearch.trim().toLowerCase();
    const riskWeight = { A: 4, B: 3, V: 2, G: 1 };

    const list = allParameters.filter((param) => {
      if (categoryFilter !== "all" && param.category !== categoryFilter)
        return false;
      if (
        trendFilter !== "all" &&
        (param.type !== "numeric" || param.trendDirection !== trendFilter)
      )
        return false;
      if (riskFilter !== "all" && param.riskLevel !== riskFilter) return false;
      if (query) {
        const haystack =
          `${param.name} ${param.categoryLabel} ${param.column}`.toLowerCase();
        if (!haystack.includes(query)) return false;
      }
      return true;
    });

    const sorted = [...list].sort((a, b) => {
      switch (sortKey) {
        case "name":
          return parameterOrder.compare(a.name, b.name);
        case "category":
          return parameterOrder.compare(
            a.categoryLabel || "",
            b.categoryLabel || "",
          );
        case "risk":
        default: {
          const diff = (Number(a.riskScore) || 0) - (Number(b.riskScore) || 0);
          if (diff !== 0) return diff;
          return (
            (riskWeight[a.riskLevel] || 0) - (riskWeight[b.riskLevel] || 0)
          );
        }
      }
    });

    if (sortDirection === "desc") sorted.reverse();
    return sorted;
  }, [
    allParameters,
    deferredSearch,
    showParameters,
    categoryFilter,
    riskFilter,
    trendFilter,
    sortKey,
    sortDirection,
  ]);

  const handleSort = useCallback(
    (key) => {
      if (sortKey === key) {
        setSortDirection((direction) => (direction === "asc" ? "desc" : "asc"));
      } else {
        setSortKey(key);
        setSortDirection(key === "name" || key === "category" ? "asc" : "desc");
      }
    },
    [sortKey],
  );

  const showRisk = useCallback((level) => {
    setSearch("");
    setCategoryFilter("all");
    setTrendFilter("all");
    setRiskFilter(level);
    setActiveTab("parameters");
  }, []);

  const showCategory = useCallback((category) => {
    setSearch("");
    setRiskFilter("all");
    setTrendFilter("all");
    setCategoryFilter(category);
    setActiveTab("parameters");
  }, []);

  const resetFilters = useCallback(() => {
    setSearch("");
    setTrendFilter("all");
    setCategoryFilter("all");
    setRiskFilter("all");
  }, []);

  const showTrend = useCallback((direction) => {
    setSearch("");
    setCategoryFilter("all");
    setRiskFilter("all");
    setTrendFilter((previous) => (previous === direction ? "all" : direction));
    setActiveTab("parameters");
  }, []);

  const filtersActive =
    search !== "" ||
    categoryFilter !== "all" ||
    riskFilter !== "all" ||
    trendFilter !== "all";

  return {
    search,
    setSearch,
    categoryFilter,
    setCategoryFilter,
    trendFilter,
    setTrendFilter,
    riskFilter,
    setRiskFilter,
    sortKey,
    setSortKey,
    sortDirection,
    setSortDirection,
    parameterView,
    setParameterView,
    alertFilter,
    setAlertFilter,
    riskCounts,
    filteredParameters,
    handleSort,
    showRisk,
    showCategory,
    resetFilters,
    showTrend,
    filtersActive,
  };
}
