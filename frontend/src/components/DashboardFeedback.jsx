import Icon from "./Icon";
import React from "react";

export function LoadingSpinner({ text = "Загрузка данных..." }) {
  return (
    <div className="loading-spinner">
      <div className="spinner" />
      <p>{text}</p>
    </div>
  );
}

export function ErrorMessage({ message, onRetry }) {
  return (
    <div className="error-message">
      <Icon name="warning" size={22} />
      <p>{message}</p>
      {onRetry && (
        <button type="button" onClick={onRetry}>
          Повторить
        </button>
      )}
    </div>
  );
}

export function EmptyState({ text }) {
  return (
    <div className="alerts-empty">
      <span className="empty-rule" />
      <p>{text}</p>
    </div>
  );
}
