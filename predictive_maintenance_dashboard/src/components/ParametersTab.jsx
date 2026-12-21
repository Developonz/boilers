import { RISK_LEVELS, SORT_OPTIONS, riskOf } from "../dashboard/risk.js";
import { EmptyState } from "./DashboardFeedback.jsx";
import Icon from "./Icon";
import { MemoSensorCard } from "./ParameterDisplays.jsx";
import { MemoParameterTable } from "./ParameterTable.jsx";
import { PanelHeader, QuickTrends } from "./PlantNavigation";
import React from "react";

export function ParametersTab({
  allParameters,
  categoryFilter,
  equipment,
  filteredParameters,
  filtersActive,
  handleSort,
  openParameter,
  parameterView,
  resetFilters,
  riskCounts,
  riskFilter,
  search,
  setCategoryFilter,
  setParameterView,
  setRiskFilter,
  setSearch,
  setSortDirection,
  setSortKey,
  showTrend,
  sortDirection,
  sortKey,
  summary,
  trendFilter,
}) {
  return (
    <section className="panel parameters-panel" aria-labelledby="params-title">
      <PanelHeader
        title={`Параметры ${equipment}`}
        subtitle={`Показано ${filteredParameters.length} из ${allParameters.length}`}
      >
        <div className="view-switch" role="group" aria-label="Вид параметров">
          <button
            type="button"
            aria-label="Таблица"
            title="Таблица"
            className={parameterView === "table" ? "is-active" : ""}
            onClick={() => setParameterView("table")}
          >
            <Icon name="table" size={17} />
          </button>
          <button
            type="button"
            aria-label="Карточки"
            title="Карточки"
            className={parameterView === "cards" ? "is-active" : ""}
            onClick={() => setParameterView("cards")}
          >
            <Icon name="grid" size={17} />
          </button>
        </div>
      </PanelHeader>
      <div className="toolbar">
        <label className="search-field">
          <Icon name="search" size={17} />
          <span className="sr-only">Поиск параметра</span>
          <input
            type="search"
            aria-label="Поиск параметра"
            placeholder="Найти параметр или канал…"
            value={search}
            onChange={(event) => setSearch(event.target.value)}
          />
        </label>
        <label className="select-field">
          <span>Категория</span>
          <select
            value={categoryFilter}
            onChange={(event) => setCategoryFilter(event.target.value)}
          >
            <option value="all">Все категории</option>
            {(summary?.byCategory || []).map((category) => (
              <option key={category.category} value={category.category}>
                {category.label} ({category.total})
              </option>
            ))}
          </select>
        </label>
        <label className="select-field">
          <span>Отклонение</span>
          <select
            value={riskFilter}
            onChange={(event) => setRiskFilter(event.target.value)}
          >
            <option value="all">Все уровни</option>
            {RISK_LEVELS.map((level) => (
              <option key={level} value={level}>
                {riskOf(level).label} · {riskOf(level).name} (
                {riskCounts[level] ?? 0})
              </option>
            ))}
          </select>
        </label>
        <label className="select-field">
          <span>Сортировка</span>
          <select
            value={`${sortKey}:${sortDirection}`}
            onChange={(event) => {
              const [key, direction] = event.target.value.split(":");
              setSortKey(key);
              setSortDirection(direction);
            }}
          >
            {SORT_OPTIONS.flatMap((option) => [
              <option
                key={`${option.value}:desc`}
                value={`${option.value}:desc`}
              >
                {option.label} · по убыванию
              </option>,
              <option key={`${option.value}:asc`} value={`${option.value}:asc`}>
                {option.label} · по возрастанию
              </option>,
            ])}
          </select>
        </label>
        {filtersActive && (
          <button
            type="button"
            className="action-button"
            onClick={resetFilters}
          >
            Сбросить
          </button>
        )}
      </div>
      <QuickTrends
        counts={summary?.trendCounts}
        selected={trendFilter}
        onSelect={showTrend}
      />
      {parameterView === "cards" ? (
        filteredParameters.length ? (
          <div className="sensor-grid">
            {filteredParameters.map((parameter) => (
              <MemoSensorCard
                key={parameter.column}
                parameter={parameter}
                onSelect={openParameter}
              />
            ))}
          </div>
        ) : (
          <EmptyState text="По выбранным фильтрам параметры не найдены" />
        )
      ) : (
        <MemoParameterTable
          parameters={filteredParameters}
          sortKey={sortKey}
          sortDirection={sortDirection}
          onSort={handleSort}
          onSelect={openParameter}
        />
      )}
    </section>
  );
}
