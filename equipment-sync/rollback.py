"""Build an inverse from a verified pair of station snapshots."""

import database


def inverse(before, after, current):
    if current != after:
        raise ValueError(
            "Каталог станции изменён после apply. Автоматическая отмена запрещена."
        )
    if any(before[k] != after[k] for k in ("boilers", "sensors")):
        raise ValueError("Различаются котлы или датчики в снимках")
    old = {e["id"]: e for e in before["equipment"]}
    new = {e["id"]: e for e in after["equipment"]}
    if not old.keys() <= new.keys() or any(
        old[k]["boiler_id"] != new[k]["boiler_id"] for k in old
    ):
        raise ValueError("Недопустимое изменение состава оборудования")

    def links(state):
        return {(r["sensor_id"], r["equipment_id"]) for r in state["links"]}

    a, b = links(before), links(after)
    created = sorted(new.keys() - old.keys())
    edits = [k for k in old if old[k] != new[k]]
    affected = {new[k]["boiler_id"] for k in created + edits}
    affected.update(new[eid]["boiler_id"] for _, eid in a ^ b)
    return {
        "remove_links": sorted(b - a),
        "restore_links": sorted(a - b),
        "delete_equipment": [(k, new[k]["boiler_id"]) for k in created],
        "restore_equipment": [
            (old[k]["external_id"], old[k]["name"], k) for k in edits
        ],
        "changed": sorted(affected),
    }


def restore(db, plan, station, before):
    database.batch(
        db,
        "DELETE FROM sensor_equipment WHERE sensor_id=%s AND equipment_id=%s",
        plan["remove_links"],
    )
    database.batch(
        db,
        "DELETE FROM equipment WHERE id=%s AND boiler_id=%s",
        plan["delete_equipment"],
    )
    database.batch(
        db,
        "UPDATE equipment SET external_id=%s,name=%s WHERE id=%s",
        plan["restore_equipment"],
    )
    database.batch(
        db,
        "INSERT INTO sensor_equipment(sensor_id,equipment_id) VALUES (%s,%s)",
        plan["restore_links"],
    )
    if database.read_state(db, station) != before:
        raise ValueError("Не удалось восстановить снимок. Транзакция отменена.")
    database.invalidate(db, plan["changed"])
