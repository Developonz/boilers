import { AlertList } from "./ParameterAlerts.jsx";
import { PanelHeader } from "./PlantNavigation";
import RejectedParameters from "./RejectedParameters";
import React from "react";

export function WarningsTab({
  alertFilter,
  alerts,
  allParameters,
  equipment,
  openParameter,
  setAlertFilter,
}) {
  return (
    <section className="panel alerts-section">
      <PanelHeader
        title="Предупреждения"
        subtitle={`${alerts.length} активных предупреждений · ${equipment}`}
      />
      <AlertList
        alerts={alerts}
        onSelect={openParameter}
        filter={alertFilter}
        onFilterChange={setAlertFilter}
      />
      <RejectedParameters parameters={allParameters} onSelect={openParameter} />
    </section>
  );
}
