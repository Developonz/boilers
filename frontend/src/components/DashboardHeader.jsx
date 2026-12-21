import { OTHER_DASHBOARD } from "../dashboard/config.js";
import Icon from "./Icon";
import React from "react";

export function DashboardHeader({
  activeError,
  busy,
  setActiveTab,
  setTheme,
  theme,
  unitScopeActive,
}) {
  return (
    <header className="app-topbar">
      <a
        className="app-brand"
        href="/"
        onClick={(event) => {
          event.preventDefault();
          setActiveTab("fleet");
        }}
      >
        <span>
          <strong>Предиктивная аналитика</strong>
        </span>
      </a>
      <nav className="scope-tabs" aria-label="Область мониторинга">
        <button
          type="button"
          className={!unitScopeActive ? "active" : ""}
          onClick={() => setActiveTab("fleet")}
        >
          Все станции
        </button>
        <button
          type="button"
          className={unitScopeActive ? "active" : ""}
          onClick={() => setActiveTab("overview")}
        >
          Детализация
        </button>
      </nav>
      <div className="topbar-meta">
        <span className="update-meta">
          <i className={activeError ? "failed" : busy ? "pending" : ""} />
          {activeError
            ? "Нет связи с сервером"
            : busy
              ? "Обновление данных"
              : "Данные получены"}
        </span>
        <button
          className="icon-button theme-toggle"
          type="button"
          title={
            theme === "dark" ? "Включить светлую тему" : "Включить тёмную тему"
          }
          aria-label={
            theme === "dark" ? "Включить светлую тему" : "Включить тёмную тему"
          }
          onClick={() =>
            setTheme((previous) => (previous === "dark" ? "light" : "dark"))
          }
        >
          <Icon name={theme === "dark" ? "sun" : "moon"} />
        </button>
        {OTHER_DASHBOARD.url !== "#" && (
          <a
            className="icon-button"
            href={OTHER_DASHBOARD.url}
            target="_blank"
            rel="noreferrer"
            aria-label={OTHER_DASHBOARD.label}
          >
            <Icon name="external" />
          </a>
        )}
      </div>
    </header>
  );
}
