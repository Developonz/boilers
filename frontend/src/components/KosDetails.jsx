import React from "react";
import { formatValue } from "../dashboard/format.js";

export default function KosDetails({ kos, parameters, openParameter }) {
  const channels = new Map(parameters.map((p) => [p.column, p.name]));
  return (
    <details className="panel expandable-panel kos-details">
      <summary>
        <span>Коэффициент оперативного состояния · расчёт</span>
        <b>Покрытие {kos.coverage}%</b>
      </summary>
      <p>
        {kos.coverage === 100
          ? "КОС " +
            formatValue(kos.minimum / 100, 2) +
            " · " +
            kos.minimum +
            " из 100"
          : "Итог недоступен. По известным показателям набрано " +
            kos.minimum +
            " из 100. Неучтённый вес — " +
            (100 - kos.coverage) +
            "%."}
      </p>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Показатель</th>
              <th>Каналы</th>
              <th>Факт</th>
              <th>Вес</th>
              <th>Коэфф.</th>
              <th>Баллы</th>
            </tr>
          </thead>
          <tbody>
            {kos.parts.map((part) => (
              <tr key={part.title}>
                <td>{part.title}</td>
                <td>
                  {part.columns.length
                    ? part.columns.map((c) =>
                        channels.has(c) ? (
                          <button
                            type="button"
                            className="text-button"
                            key={c}
                            onClick={() => openParameter(channels.get(c))}
                          >
                            {c}
                          </button>
                        ) : (
                          <div key={c}>{c}</div>
                        ),
                      )
                    : "Нет однозначной привязки"}
                </td>
                <td>
                  {part.fact == null ? "Нет данных" : formatValue(part.fact, 3)}
                </td>
                <td>{part.weight}%</td>
                <td>
                  {part.coefficient == null
                    ? "—"
                    : formatValue(part.coefficient, 1)}
                </td>
                <td>
                  {part.coefficient == null
                    ? "—"
                    : Math.round(part.weight * part.coefficient)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        Для нескольких точек используется среднее. Тревоги ААКР рассчитываются
        отдельно.
      </p>
    </details>
  );
}
