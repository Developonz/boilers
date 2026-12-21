import { formatRatio, trendClass } from "../dashboard/format.js";
import { EmptyState } from "./DashboardFeedback.jsx";
import Icon from "./Icon";
import { Badge } from "./RiskLabels.jsx";
import React from "react";

const TABLE_COLUMNS = [
  { key: "name", label: "Параметр", sortable: true },
  { key: "category", label: "Категория", sortable: true },
  {
    key: "risk",
    label: "Коэффициент отклонения",
    sortable: true,
    align: "right",
  },
  { key: "trend", label: "Тренд", sortable: false },
  { key: "level", label: "Группа", sortable: false, align: "center" },
];

function ParameterTable({
  parameters,
  sortKey,
  sortDirection,
  onSort,
  onSelect,
}) {
  if (!parameters || parameters.length === 0) {
    return (
      <EmptyState text="Параметры не найдены — измените условия фильтрации" />
    );
  }
  return (
    <div className="table-scroll">
      <table>
        <thead>
          <tr>
            {TABLE_COLUMNS.map((column) => (
              <th
                key={column.key}
                style={column.align ? { textAlign: column.align } : undefined}
              >
                {column.sortable ? (
                  <button
                    type="button"
                    className="th-sort"
                    onClick={() => onSort(column.key)}
                  >
                    {column.label}
                    <span className="sort-arrow">
                      <Icon
                        name={
                          sortKey === column.key && sortDirection === "asc"
                            ? "arrowUp"
                            : "down"
                        }
                        size={12}
                      />
                    </span>
                  </button>
                ) : (
                  column.label
                )}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {parameters.map((param) => (
            <tr
              key={param.column}
              tabIndex={0}
              className={
                param.riskLevel === "A"
                  ? "critical-row clickable-row"
                  : "clickable-row"
              }
              onClick={() => onSelect(param.name)}
              onKeyDown={(event) => {
                if (event.key === "Enter") onSelect(param.name);
              }}
              title="Открыть детали параметра"
            >
              <td>
                <span className="parameter-cell">
                  {param.name}
                  <span>
                    {param.type === "state"
                      ? "Состояние механизма"
                      : param.column}
                  </span>
                </span>
              </td>
              <td>{param.categoryLabel}</td>
              <td className="numeric">{formatRatio(param.riskScore)}</td>
              <td className={`trend ${trendClass(param.trendDirection)}`}>
                {param.trend}
              </td>
              <td style={{ textAlign: "center" }}>
                {param.type === "numeric" ? (
                  <Badge
                    level={param.riskLevel}
                    suppressed={param.alarmSuppressed}
                  />
                ) : (
                  param.currentLabel || "Нет данных"
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export const MemoParameterTable = React.memo(ParameterTable);
