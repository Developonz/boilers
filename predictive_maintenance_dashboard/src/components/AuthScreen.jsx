import React from "react";
import Icon from "./Icon";
import "../styles.css";

export default function AuthScreen({ title, message, error = false, note }) {
  return (
    <main className="auth-page">
      <section className="auth-card" role={error ? "alert" : "status"}>
        <span className="auth-brand">
          <Icon name={error ? "warning" : "plant"} size={29} />
        </span>
        <h1>{title}</h1>
        <p>{message}</p>
        {note && <p className="auth-note">{note}</p>}
        {!error && <div className="spinner" aria-hidden="true" />}
      </section>
    </main>
  );
}
