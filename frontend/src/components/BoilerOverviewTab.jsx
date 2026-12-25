import { formatValue } from "../dashboard/format.js";
import AttentionPanel from "./AttentionPanel";
import HistoryChart from "./HistoryChart";
import Icon from "./Icon";
import { DiagnosticsPanels, StateCards } from "./ParameterDisplays.jsx";
import { PanelHeader, QuickTrends } from "./PlantNavigation";
import { CategoryBlocks, RiskBars } from "./RiskLabels.jsx";
import React from "react";

export function BoilerOverviewTab({
  allParameters,
  categoryFilter,
  changingDate,
  dashboard,
  levelThresholds,
  openParameter,
  overview,
  riskCounts,
  riskFilter,
  setActiveTab,
  showCategory,
  showRisk,
  showTrend,
  summary,
  trendFilter,
}) {
  return (
    <div className="overview-content">
      <div className="overview-primary">
        <HistoryChart
          aakr={summary?.healthMethod === "aakr-ratio-v1"}
          points={summary?.healthSeries || []}
          historyPending={changingDate ? false : summary?.healthHistoryPending}
          tppId={dashboard?.overview?.tppId}
          kaId={dashboard?.overview?.kaId}
          at={dashboard?.overview?.asOf}
          calculationId={dashboard?.storage?.calculationId}
        />
        <AttentionPanel
          parameters={allParameters}
          onSelect={openParameter}
          onOpenAlerts={() => setActiveTab("alerts")}
          formatValue={formatValue}
        />
      </div>
      <div className="analysis-grid">
        <section className="panel categories-panel">
          <PanelHeader
            title="Категории и тренды"
            subtitle="Выберите категорию или направление изменения"
          />
          <CategoryBlocks
            categories={summary?.byCategory}
            activeCategory={categoryFilter}
            onSelect={showCategory}
          />
          <div className="trend-block">
            <h3>
              Изменение параметров за {overview?.observationHours ?? "—"} ч
            </h3>
            <QuickTrends
              counts={summary?.trendCounts}
              selected={trendFilter}
              onSelect={showTrend}
            />
          </div>
        </section>
        <section className="panel risk-panel">
          <PanelHeader
            title="Распределение отклонений"
            subtitle="Выберите уровень для просмотра параметров"
          />
          <RiskBars
            byRisk={riskCounts}
            activeRisk={riskFilter}
            onSelect={showRisk}
            thresholds={levelThresholds}
          />
        </section>
      </div>
      <details className="panel expandable-panel">
        <summary>
          <span>Состояние механизмов</span>
          <b>{summary?.states?.length || 0}</b>
          <Icon name="down" size={15} />
        </summary>
        <StateCards states={summary?.states} onSelect={openParameter} />
      </details>
      <details className="panel expandable-panel">
        <summary>
          <span>Диагностика каналов</span>
          <b>
            {(summary?.frozen?.length || 0) +
              (summary?.unavailable?.length || 0) +
              (summary?.missing?.length || 0)}
          </b>
          <Icon name="down" size={15} />
        </summary>
        <DiagnosticsPanels
          frozen={summary?.frozen}
          unavailable={summary?.unavailable}
          missing={summary?.missing}
          onSelect={openParameter}
        />
      </details>
    </div>
  );
}
