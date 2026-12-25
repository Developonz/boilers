import { AsOfFilter } from "./components/AsOfFilter.jsx";
import { BoilerOverviewTab } from "./components/BoilerOverviewTab.jsx";
import { BoilerStatus } from "./components/BoilerStatus.jsx";
import { EmptyState } from "./components/DashboardFeedback.jsx";
import { DashboardHeader } from "./components/DashboardHeader.jsx";
import FleetOverview from "./components/FleetOverview";
import Icon from "./components/Icon";
import { DashboardSkeleton } from "./components/LoadingBlocks";
import { ParameterModal } from "./components/ParameterModal.jsx";
import { ParametersTab } from "./components/ParametersTab.jsx";
import { BoilerStrip, StationTabs } from "./components/PlantNavigation";
import { WarningsTab } from "./components/WarningsTab.jsx";
import { formatDateTime, formatValue } from "./dashboard/format.js";
import { useBoilerSelection } from "./dashboard/useBoilerSelection.js";
import { useBoilerSnapshot } from "./dashboard/useBoilerSnapshot.js";
import { useFleetOverview } from "./dashboard/useFleetOverview.js";
import { useParameterDetails } from "./dashboard/useParameterDetails.js";
import { useParameterFilters } from "./dashboard/useParameterFilters.js";
import { ModelAccuracy } from "./ExpertReview";
import React, { useMemo } from "react";
import { buildBoilerCards } from "./dashboard/boilerCards.js";
import {
  useDashboardLocation,
  useDashboardQuery,
} from "./dashboard/useDashboardLocation.js";
import "./styles.css";
import KosDetails from "./components/KosDetails.jsx";
import { DiagnosticRules, useDiagnostics } from "./components/DiagnosticRules.jsx";

export default function App() {
  const { urlParams, asOf, setAsOf, activeTab, setActiveTab, theme, setTheme } =
    useDashboardLocation();

  const {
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
  } = useBoilerSelection(urlParams);

  const {
    dashboard,
    previousDashboard,
    visibleDashboard,
    changingDate,
    selectedKey,
    sourceRanges,
    sourceState,
    loading,
    refreshing,
    error: snapshotError,
    calculationProgress,
    prepareDashboardSelection,
    loadDashboard,
    clearSnapshotCache,
    cachedBoiler,
  } = useBoilerSnapshot({ selectedTpp, selectedKa, asOf, selectionLoading });
  const error = selectionError || snapshotError;

  const { fleet, fleetLoading, fleetError, loadFleet, clearFleetCache } =
    useFleetOverview({
      selectedTpp,
      selectedKa,
      asOf,
      selectedKey,
      selectionLoading,
      dashboard,
      error,
      activeTab,
    });

  const {
    selectedName,
    detail,
    detailLoading,
    detailError,
    openParameter,
    closeModal,
    onReviewSaved,
  } = useParameterDetails({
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
  });

  const preliminaryState =
    sourceState?.key === selectedKey ? sourceState.payload : null;
  const previewMode = Boolean(preliminaryState?.operatingState && !dashboard);
  const previewPaused = previewMode && preliminaryState.assessmentPaused;
  const overview = previewMode
    ? { ...visibleDashboard?.overview, ...preliminaryState }
    : visibleDashboard?.overview;
  const summary = previewPaused
    ? {
        ...visibleDashboard?.summary,
        healthScore: null,
        kos: null,
        worst: null,
        classifier: preliminaryState.classifier,
      }
    : visibleDashboard?.summary;
  const unitRange = preliminaryState?.dataRange || dashboard?.overview?.dataRange
    || sourceRanges[`${selectedTpp}:${selectedKa}`] || previousDashboard?.overview?.dataRange;
  const dataRange = activeTab === "fleet" ? fleet?.dataRange : unitRange;
  const effectiveAsOf = activeTab === "fleet"
    ? asOf || fleet?.asOf || dataRange?.end
    : dashboard?.overview?.asOf || preliminaryState?.asOf || asOf
      || unitRange?.end || previousDashboard?.overview?.asOf;
  const alerts = previewPaused ? [] : visibleDashboard?.alerts || [];
  const equipment = overview?.equipmentName || "—";

  const allParameters = useMemo(
    () =>
      previewPaused ? [] : Object.values(visibleDashboard?.parameters || {}),
    [visibleDashboard, previewPaused],
  );
  const diagnostics = useDiagnostics(previewMode || activeTab === "fleet" ? null : overview, allParameters, visibleDashboard?.storage?.calculationId);

  const {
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
  } = useParameterFilters({
    urlParams,
    activeTab,
    setActiveTab,
    allParameters,
  });

  useDashboardQuery({
    tpp: selectedTpp,
    ka: selectedKa,
    at: asOf,
    tab: activeTab,
    search,
    category: categoryFilter,
    risk: riskFilter,
    trend: trendFilter,
  });

  const changeDate = (date) => {
    if (date === asOf) return;
    closeModal();
    setAsOf(date);
  };

  const unitScopeActive = activeTab !== "fleet";
  const busy = unitScopeActive
    ? refreshing || loading || selectionLoading || changingDate
    : fleetLoading;
  const activeError = unitScopeActive ? error : fleetError;
  const levelThresholds = overview?.model?.levelThresholds;
  const chosenUnit = availableKas.find((item) => item.id === selectedKa);
  const currentStation = tpps.find((item) => item.id === selectedTpp);
  const changeBoiler = (tppId, kaId, knownUnits = []) => {
    closeModal();
    resetFilters();
    setSelectionError(null);
    if (tppId !== selectedTpp) {
      setSelectedTpp(tppId);
      setAvailableKas(knownUnits);
      setSelectionLoading(true);
    }
    setSelectedKa(kaId);
    prepareDashboardSelection(tppId, kaId);
    setActiveTab("overview");
  };
  const chooseStation = (tppId) => {
    if (tppId !== selectedTpp) changeBoiler(tppId, "");
    else if (activeTab === "fleet") setActiveTab("overview");
  };
  const chooseUnit = (kaId) => {
    if (kaId !== selectedKa) changeBoiler(selectedTpp, kaId);
    else setActiveTab("overview");
  };
  const openFleetUnit = (tppId, kaId) => {
    if (tppId === selectedTpp && kaId === selectedKa) {
      setActiveTab("overview");
      return;
    }
    const station = fleet?.stations?.find((item) => item.id === tppId);
    changeBoiler(tppId, kaId, station?.units);
  };

  const cards = buildBoilerCards({
    units: availableKas,
    fleet,
    tppId: selectedTpp,
    kaId: selectedKa,
    dashboard,
    preliminaryState: previewMode ? preliminaryState : null,
    overview,
    healthScore: summary?.healthScore,
    calculationProgress,
    loading,
    cachedBoiler,
    fleetLoading,
    fleetError,
  });
  const unitTabs = [
    { id: "overview", label: "Обзор" },
    { id: "parameters", label: "Параметры", count: allParameters.length },
    { id: "alerts", label: "Предупреждения", count: alerts.length },
    { id: "diagnostics", label: "Диагностика", count: diagnostics.count },
  ];

  return (
    <main className="app-shell">
      <DashboardHeader
        activeError={activeError}
        busy={busy}
        setActiveTab={setActiveTab}
        setTheme={setTheme}
        theme={theme}
        unitScopeActive={unitScopeActive}
      />
      <div className="workspace">
        <div className="control-bar">
          <AsOfFilter
            key={unitScopeActive ? JSON.stringify([selectedTpp, selectedKa]) : "fleet"}
            value={asOf}
            effective={effectiveAsOf}
            range={dataRange}
            onChange={changeDate}
          />
          <button
            type="button"
            className="action-button refresh-button"
            onClick={() =>
              unitScopeActive
                ? loadDashboard({ silent: true, force: true })
                : loadFleet({ force: true })
            }
            disabled={
              unitScopeActive ? refreshing || !selectedKa : fleetLoading
            }
          >
            <Icon name="refresh" size={15} />
            {refreshing ? "Обновление…" : "Обновить"}
          </button>
          <span className="snapshot-label">
            <Icon name="clock" size={14} />
            {effectiveAsOf ? formatDateTime(effectiveAsOf) : "Момент не выбран"}
          </span>
        </div>
        {unitScopeActive && (
          <StationTabs
            stations={tpps}
            selected={selectedTpp}
            onSelect={chooseStation}
            loading={selectionLoading}
          />
        )}
        {unitScopeActive && (
          <BoilerStrip
            units={cards}
            selected={unitScopeActive ? selectedKa : null}
            onSelect={chooseUnit}
            loading={selectionLoading}
          />
        )}

        {activeTab === "fleet" ? (
          <>
            <div className="page-heading">
              <div>
                <h1>Состояние станций</h1>
              </div>
              <span className="muted">
                {fleet?.summary?.stationsTotal ?? tpps.length} станций ·{" "}
                {fleet?.summary?.unitsTotal ?? "—"} котлоагрегатов
              </span>
            </div>
            <FleetOverview
              data={fleet}
              loading={fleetLoading}
              error={fleetError}
              onRetry={loadFleet}
              onOpenUnit={openFleetUnit}
              formatValue={formatValue}
              stations={tpps}
            />
          </>
        ) : (
          <>
            <div className="page-heading">
              <div>
                <p className="breadcrumb">
                  {currentStation?.name || overview?.tppName || "Станция"}
                  <span>/</span>
                  {chosenUnit?.description || "Котельное оборудование"}
                </p>
                <h1>Котлоагрегат {chosenUnit?.name || equipment}</h1>
              </div>
              <ModelAccuracy
                value={overview?.modelAccuracy ?? chosenUnit?.modelAccuracy}
                metric={
                  overview?.modelAccuracyMetric ||
                  chosenUnit?.modelAccuracyMetric ||
                  "precision"
                }
              />
            </div>
            {error && (
              <div className="inline-error">
                <Icon name="warning" />
                {error}
                {dashboard ? " · Показаны последние полученные данные" : ""}
                <button
                  type="button"
                  onClick={() => loadDashboard({ silent: true, force: true })}
                >
                  Повторить
                </button>
              </div>
            )}
            {!visibleDashboard &&
            (loading || selectionLoading || (selectedKa && !error)) ? (
              <DashboardSkeleton
                tab={activeTab}
                status={calculationProgress?.status}
                operatingState={preliminaryState}
              />
            ) : !visibleDashboard ? (
              <EmptyState text="Выберите доступный котлоагрегат" />
            ) : (
              <div
                className={`unit-results ${refreshing || loading || changingDate ? "is-refreshing" : ""}`}
                aria-busy={refreshing || loading || changingDate}
              >
                {(refreshing || loading || changingDate) && (
                  <div className="calculation-notice" role="status">
                    <span className="inline-loader" />
                    {changingDate && previousDashboard.overview?.asOf
                      ? `Загружаем выбранный час. Показаны данные за ${formatDateTime(previousDashboard.overview.asOf)}`
                      : "Обновление данных выбранного котла…"}
                  </div>
                )}
                <BoilerStatus
                  openParameter={openParameter}
                  overview={overview}
                  summary={summary}
                />
                {summary?.kos && (
                  <KosDetails kos={summary.kos} parameters={allParameters} openParameter={openParameter} />
                )}
                {overview?.operatingStateWarning && (
                  <div className="inline-notice">
                    <Icon name="warning" />
                    {overview.operatingStateWarning}
                  </div>
                )}
                {overview?.storage && overview.storage.status !== "ok" && (
                  <div className="inline-notice">
                    Экспертные решения и запись в БД недоступны:{" "}
                    {overview.storage.reason}
                  </div>
                )}
                {summary?.suppressedCount > 0 && (
                  <div className="inline-notice">
                    Тревоги {summary.suppressedCount} датчиков опровергнуты
                    экспертами. Исходные коэффициенты сохранены.
                  </div>
                )}
                {dashboard?.cacheWarning && (
                  <div className="inline-notice">{dashboard.cacheWarning}</div>
                )}
                <nav
                  className="unit-tabs"
                  aria-label="Разделы выбранного котлоагрегата"
                >
                  {unitTabs.map((tab) => (
                    <button
                      type="button"
                      key={tab.id}
                      className={activeTab === tab.id ? "active" : ""}
                      onClick={() => setActiveTab(tab.id)}
                    >
                      {tab.label}
                      {tab.count !== undefined && <span>{tab.count}</span>}
                    </button>
                  ))}
                </nav>
                {summary?.statusCritical && (
                  <div className="alert-banner">
                    <Icon name="warning" />
                    <div>
                      <strong>
                        {overview?.technicalStatusLabel ||
                          "Критические отклонения"}
                      </strong>
                      <p>
                        Отклонения сохраняются не менее{" "}
                        {overview?.model?.persistHours ?? 3} ч. Проверьте
                        параметры и связанное оборудование.
                      </p>
                    </div>
                    <button
                      type="button"
                      onClick={() => setActiveTab("alerts")}
                    >
                      Перейти к предупреждениям
                      <Icon name="chevron" size={14} />
                    </button>
                  </div>
                )}

                {["overview", "diagnostics"].includes(activeTab) && (
                  <DiagnosticRules data={diagnostics} compact={activeTab === "overview"}
                    showAll={() => setActiveTab("diagnostics")} openParameter={openParameter} />
                )}
                {activeTab === "overview" && (
                  <BoilerOverviewTab
                    allParameters={allParameters}
                    categoryFilter={categoryFilter}
                    changingDate={changingDate}
                    dashboard={dashboard}
                    levelThresholds={levelThresholds}
                    openParameter={openParameter}
                    overview={overview}
                    riskCounts={riskCounts}
                    riskFilter={riskFilter}
                    setActiveTab={setActiveTab}
                    showCategory={showCategory}
                    showRisk={showRisk}
                    showTrend={showTrend}
                    summary={summary}
                    trendFilter={trendFilter}
                  />
                )}

                {activeTab === "parameters" && (
                  <ParametersTab
                    allParameters={allParameters}
                    categoryFilter={categoryFilter}
                    equipment={equipment}
                    filteredParameters={filteredParameters}
                    filtersActive={filtersActive}
                    handleSort={handleSort}
                    openParameter={openParameter}
                    parameterView={parameterView}
                    resetFilters={resetFilters}
                    riskCounts={riskCounts}
                    riskFilter={riskFilter}
                    search={search}
                    setCategoryFilter={setCategoryFilter}
                    setParameterView={setParameterView}
                    setRiskFilter={setRiskFilter}
                    setSearch={setSearch}
                    setSortDirection={setSortDirection}
                    setSortKey={setSortKey}
                    showTrend={showTrend}
                    sortDirection={sortDirection}
                    sortKey={sortKey}
                    summary={summary}
                    trendFilter={trendFilter}
                  />
                )}

                {activeTab === "alerts" && (
                  <WarningsTab
                    alertFilter={alertFilter}
                    alerts={alerts}
                    allParameters={allParameters}
                    equipment={equipment}
                    openParameter={openParameter}
                    setAlertFilter={setAlertFilter}
                  />
                )}
              </div>
            )}
          </>
        )}
        <footer className="dashboard-footer">
          <span>
            Предиктивная аналитика
            <span className="footer-divider" />
            {unitScopeActive
              ? overview?.dataSourceLabel || "Источник не получен"
              : fleet?.dataSourceLabel || "Источник не получен"}
          </span>
          <span>Момент оценки: {formatDateTime(effectiveAsOf)}</span>
        </footer>
      </div>
      {selectedName && (
        <ParameterModal
          diagnostics={diagnostics}
          parameterName={selectedName}
          detail={detail}
          loading={detailLoading}
          error={detailError}
          onClose={closeModal}
          onRetry={() => openParameter(selectedName)}
          tppId={selectedTpp}
          boilerId={selectedKa}
          onReviewSaved={onReviewSaved}
          thresholds={levelThresholds}
        />
      )}
    </main>
  );
}
