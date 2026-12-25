import { useEffect, useMemo, useState } from "react";

const TABS = ["fleet", "overview", "parameters", "alerts", "diagnostics"];

export function useDashboardLocation() {
  const urlParams = useMemo(
    () => new URLSearchParams(globalThis.location?.search),
    [],
  );
  const [asOf, setAsOf] = useState(() => urlParams.get("at") || "");
  const [activeTab, setActiveTab] = useState(() => {
    const tab = urlParams.get("tab");
    return TABS.includes(tab) ? tab : "overview";
  });
  const [theme, setTheme] = useState(() =>
    globalThis.localStorage?.getItem("dashboard-theme") === "light"
      ? "light"
      : "dark",
  );

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    window.localStorage.setItem("dashboard-theme", theme);
  }, [theme]);

  return { urlParams, asOf, setAsOf, activeTab, setActiveTab, theme, setTheme };
}

export function useDashboardQuery({
  tpp,
  ka,
  at,
  tab,
  search,
  category,
  risk,
  trend,
}) {
  useEffect(() => {
    const url = new URL(window.location.href);
    for (const [name, value] of Object.entries({
      tpp,
      ka,
      at,
      tab,
      search,
      category,
      risk,
      trend,
    })) {
      if (value && value !== "all") url.searchParams.set(name, value);
      else url.searchParams.delete(name);
    }
    if (url.href !== window.location.href)
      window.history.replaceState(null, "", url);
  }, [tpp, ka, at, tab, search, category, risk, trend]);
}
