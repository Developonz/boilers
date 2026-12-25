"""Identity shared by the KHD importer and the dashboard."""

import os
from dataclasses import dataclass

from shared.storage.keys import digest


def kos_enabled():
    flag = os.getenv("KOS_ENABLED", "true").strip().lower()
    if flag not in {"true", "1", "on", "yes", "false", "0", "off", "no"}:
        raise ValueError("KOS_ENABLED: true или false")
    return flag in {"true", "1", "on", "yes"}


def station_id():
    return os.getenv("KHD_STATION_ID") or "1"


@dataclass(frozen=True)
class KosSource:
    schema: str
    table: str
    station: str
    alpha: str
    leakage: str
    shift: int

    @property
    def key(self):
        return digest(
            [
                self.schema,
                self.table,
                self.station,
                self.alpha,
                self.leakage,
                self.shift,
            ]
        )

    @classmethod
    def from_env(cls):
        def setting(key):
            return os.getenv("KHD_KOS_" + key, "").strip()

        if not kos_enabled() or not setting("TABLE"):
            return None
        source = cls(
            setting("SCHEMA") or os.getenv("KHD_SCHEMA") or "dw_gen",
            setting("TABLE"),
            setting("STATION"),
            setting("ALPHA"),
            setting("LEAKAGE"),
            int(setting("SHIFT_H") or "0"),
        )
        if (
            not all((source.station, source.alpha, source.leakage))
            or source.alpha == source.leakage
        ):
            raise ValueError(
                "Заполните KHD_KOS_STATION и разные KHD_KOS_ALPHA, KHD_KOS_LEAKAGE"
            )
        return source
