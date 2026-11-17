"""Masked conditional queries against ONE fitted AAKR dictionary.

This view owns no training rows or estimators. Numeric distances are calculated
once per chunk and combined through masks that omit each output's own inputs.
"""

import numpy as np

from ...preprocessing.encoding import categorical_values
from ..aakr_memory import times
from ..aakr_runtime import neighborhood_distance


class ConditionalQueries:
    def _encode(self, features):
        if getattr(self.model, "sensor_input_mode", None) != "all":
            return self.model._numeric_features(features)
        # Classical primary queries require complete vectors; a masked condition
        # query can legitimately omit its own input, so use the frozen medians.
        encoder = self.model.encoder
        f = encoder.native(features)
        columns = []
        for c in encoder.columns:
            if c in encoder.categories:
                columns.extend((f[c].eq(v).to_numpy(float) for v in encoder.categories[c]))
                columns.append((~f[c].isin(encoder.categories[c])).to_numpy(float))
            else:
                columns.append(
                    ((f[c] - encoder.medians[c]) / encoder.scales[c]).fillna(0).to_numpy(float)
                )
        return np.column_stack(columns) if columns else np.empty((len(features), 0))

    def __init__(self, model, views):
        self.model, self.views = model, views
        self.policy = getattr(model, "aakr_settings", model.cfg["aakr_policy"])
        self.names = list(views)
        allowed = set().union(*(set(h.columns) for h in views.values())) if views else set()
        positions, numeric_names = [], []
        position = 0
        cats = set(getattr(model, "aakr_category_columns", model.encoder.categories))
        distance = set(getattr(model.kernel, "distance_columns", ()))
        modern = hasattr(model.kernel, "distance_columns")
        for c in model.encoder.columns:
            if c in model.encoder.categories:
                position += len(model.encoder.categories[c]) + 1
            else:
                if (
                    c in allowed
                    and c not in cats
                    and c not in ("month_sin", "month_cos")
                    and (not modern or position in distance)
                ):
                    positions.append(position)
                    numeric_names.append(c)
                position += 1 if getattr(model, "sensor_input_mode", None) == "all" else 2
        self.positions = np.asarray(positions, dtype=int)
        self.numeric_names = numeric_names
        # Group coordinates by their inclusion masks. Multiplying by zero avoids
        # subtracting the excluded sensor's huge squared error from a total,
        # which would cause catastrophic cancellation during an actual fault.
        masks = np.array(
            [[name in h.columns for h in views.values()] for name in numeric_names], dtype=bool
        )
        self.constant_positions = (
            np.flatnonzero(masks.all(axis=1)) if len(masks) else np.empty(0, int)
        )
        groups = {}
        for k, mask in enumerate(masks):
            if not mask.all():
                groups.setdefault(tuple(mask), []).append(k)
        self.groups = list(groups.values())
        self.group_masks = np.array(list(groups), dtype=float).reshape(len(groups), len(views))
        self.counts = masks.sum(axis=0) if len(masks) else np.zeros(len(views), int)
        self.memory_numeric = model.kernel.Mc[:, self.positions].astype(float)
        self.categories = [
            c for c in model.encoder.columns if c in allowed and c in cats and c != "unit"
        ]
        self.memory_categories = {
            c: categorical_values(model.memory_f[c]).to_numpy(str) for c in self.categories
        }
        self.memory_values = model.memory_f.reindex(columns=self.names).to_numpy(float)
        self.neighbor_names = list(dict.fromkeys(s for h in views.values() for s in h.neighbors))
        self.neighbor_positions = {s: i for i, s in enumerate(self.neighbor_names)}
        self.neighbor_scale = np.array(
            [model.scale[model.targets.index(s)] for s in self.neighbor_names]
        )
        self.neighbor_center = np.array(
            [model.centers[model.targets.index(s)] for s in self.neighbor_names]
        )
        self.memory_neighbors = (
            model.memory_y.reindex(columns=self.neighbor_names).to_numpy(float)
            - self.neighbor_center
        ) / self.neighbor_scale
        self.memory_days = times(model.memory_f).dayofyear.to_numpy()
        self.memory_units = (
            model.memory_f.index.get_level_values("unit").astype(str).to_numpy()
            if "unit" in model.memory_f.index.names
            else None
        )

    def blocks(self, features):
        m = len(self.model.memory_f)
        chunk = max(1, min(64, 2_000_000 // max(1, m * max(1, len(self.groups), len(self.names)))))
        encoded = self._encode(features)
        coordinates = (
            self.model.kernel._cond(encoded, np.empty((len(encoded), 0)))
            .astype(np.float32)[:, self.positions]
            .astype(float)
        )
        query_categories = {
            c: categorical_values(features[c]).to_numpy(str) for c in self.categories
        }
        days = times(features).dayofyear.to_numpy()
        units = (
            features.index.get_level_values("unit").astype(str).to_numpy()
            if "unit" in features.index.names
            else np.repeat(features.attrs.get("condition_unit", ""), len(features))
        )
        for a in range(0, len(features), chunk):
            sl = slice(a, min(a + chunk, len(features)))
            f = features.iloc[sl]
            q = coordinates[sl]
            mem = self.memory_numeric
            common = self.constant_positions
            base = (
                np.square(q[:, common]).sum(1)[:, None]
                + np.square(mem[:, common]).sum(1)[None]
                - 2 * q[:, common] @ mem[:, common].T
            )
            if self.groups:
                distances = np.stack(
                    [
                        np.square(q[:, None, group] - mem[None, :, group]).sum(-1)
                        for group in self.groups
                    ],
                    axis=-1,
                )
                conditional = distances.reshape(-1, len(self.groups)) @ self.group_masks
                conditional = conditional.reshape(len(f), m, len(self.views))
            else:
                conditional = np.zeros((len(f), m, len(self.views)))
            mismatch = {
                col: (
                    (query_categories[col][sl, None] != ref[None])
                    | (query_categories[col][sl, None] == "__MISSING__")
                )
                for col, ref in self.memory_categories.items()
            }
            angle = 2 * np.pi * (days[sl, None] - self.memory_days[None]) / 365.25
            season = (
                self.policy["season_weight"] * (1 - np.cos(angle))
                if self.policy["enabled"]
                else 0.0
            )
            for j, (sensor, view) in enumerate(self.views.items()):
                dc = np.maximum(base + conditional[:, :, j], 0)
                count = int(self.counts[j])
                categories = [s for s in self.categories if s in view.columns]
                cat = sum((mismatch[s].astype(float) for s in categories), np.zeros_like(dc))
                if categories:
                    cat *= self.policy["categorical_weight"] / len(categories)
                allowed = np.ones(dc.shape, bool)
                if self.memory_units is not None:
                    same_unit = units[sl, None] == self.memory_units[None]
                    allowed &= same_unit | ~same_unit.any(axis=1)[:, None]
                if self.policy["regime_gate"]:
                    for name in categories:
                        if name in getattr(self.model, "aakr_regimes", categories):
                            allowed &= ~mismatch[name]
                context = np.where(allowed, dc / max(count, 1) + cat, np.inf)
                yield sl, j, sensor, view, dc, count, cat + season, allowed, context

    def fit_support(self):
        memory = self.model.memory_f
        # Temporal probes balanced across units; no second diversity selection.
        if hasattr(memory.index, "names") and "unit" in memory.index.names:
            units = memory.index.get_level_values("unit")
            parts = [np.flatnonzero(units == u) for u in units.unique()]
        else:
            parts = [np.arange(len(memory))]
        probes = np.sort(
            np.concatenate(
                [
                    rows[
                        np.linspace(
                            0, len(rows) - 1, min(len(rows), max(1, 96 // len(parts)))
                        ).astype(int)
                    ]
                    for rows in parts
                ]
            )
        )
        sample = memory.iloc[probes]
        near = {s: [] for s in self.names}
        density = {s: [] for s in self.names}
        for sl, _, sensor, _, _, _, _, allowed, context in self.blocks(sample):
            context[
                times(sample.iloc[sl]).to_numpy()[:, None] == times(memory).to_numpy()[None]
            ] = np.inf
            near[sensor].extend(context.min(1))
            if self.policy["bandwidth"] == "adaptive":
                density[sensor].extend(
                    neighborhood_distance(
                        context,
                        allowed,
                        min(self.policy["adaptive_neighbors"], max(1, len(memory) - 1)),
                    )
                )
        for sensor, view in self.views.items():
            values = np.asarray(near[sensor])
            values = values[np.isfinite(values)]
            view.support_limit = (
                max(float(np.quantile(values, self.policy["support_quantile"])), 1e-6)
                if len(values)
                else 1.0
            )
            values = np.asarray(density[sensor])
            values = values[np.isfinite(values)]
            view.density_reference = max(float(np.median(values)), 1e-6) if len(values) else None

    def predict(self, features, actual):
        shape = (len(features), len(self.names))
        mean, spread = np.full(shape, np.nan), np.full(shape, np.nan)
        query_neighbors = (
            actual.reindex(columns=self.neighbor_names).to_numpy(float) - self.neighbor_center
        ) / self.neighbor_scale
        for sl, j, _, view, dc, count, offset, allowed, context in self.blocks(features):
            width = np.full((dc.shape[0], 1), self.model.kernel.h)
            if self.policy["bandwidth"] == "adaptive" and view.density_reference is not None:
                local = neighborhood_distance(
                    context,
                    allowed,
                    min(self.policy["adaptive_neighbors"], max(1, len(self.model.memory_f) - 1)),
                )
                factor = np.sqrt(np.maximum(local, 1e-12) / view.density_reference)
                width *= np.clip(
                    np.where(np.isfinite(factor), factor, 1),
                    self.policy["adaptive_min"],
                    self.policy["adaptive_max"],
                )[:, None]
            idx = [self.neighbor_positions[s] for s in view.neighbors]
            qn, mn = query_neighbors[sl][:, idx], self.memory_neighbors[:, idx]
            difference = np.square(qn[:, None] - mn[None])
            valid = np.isfinite(difference)
            difference = np.where(valid, difference, 0)

            def weights(penalties=None):
                use = valid if penalties is None else valid * penalties[:, None]
                d2 = (dc + (difference * use).sum(-1)) / np.maximum(count + use.sum(-1), 1) + offset
                d2 = np.where(allowed, d2, np.inf)
                minimum = d2.min(1, keepdims=True)
                d2 -= np.where(np.isfinite(minimum), minimum, 0)
                return np.exp(-d2 / np.square(width))

            w = weights()
            if idx:
                ok = np.isfinite(mn)
                den = w @ ok.astype(float)
                expected = (w @ np.where(ok, mn, 0)) / np.where(den > 0, den, 1)
                residual = np.abs(qn - expected)
                if self.model.method == "AAKRRobust":
                    ratio = residual / self.policy["penalty_threshold"]
                    penalties = np.where(
                        ratio > 1,
                        1 / (1 + np.maximum(ratio, 0) ** self.policy["penalty_power"]),
                        1.0,
                    )
                    order = np.argsort(-np.nan_to_num(residual, nan=0), axis=1)
                    chosen = np.zeros_like(penalties, bool)
                    np.put_along_axis(
                        chosen,
                        order[
                            :,
                            : max(1, int(np.ceil(len(idx) * self.policy["max_penalty_fraction"]))),
                        ],
                        True,
                        axis=1,
                    )
                    w = weights(np.where(chosen & np.isfinite(penalties), penalties, 1))
                else:
                    w = weights(np.where(residual > self.model.kernel.robust_thr, 0.0, 1.0))
            values = self.memory_values[:, j]
            good = np.isfinite(values)
            w = w * good[None]
            mass = w.sum(1)
            safe = np.where(mass > 0, mass, 1)
            values = np.where(good, values, 0)
            center = w @ values / safe
            mean[sl, j] = np.where(mass > 0, center, np.nan)
            if self.policy["spread_mode"] == "local":
                variance = np.maximum(w @ np.square(values) / safe - np.square(center), 0)
                effective = np.square(mass) / np.maximum(np.square(w).sum(1), 1e-300)
                supported = np.isfinite(context.min(1)) & (context.min(1) <= view.support_limit)
                spread[sl, j] = np.where(
                    (effective >= self.policy["spread_min_effective"]) & supported,
                    np.maximum(np.sqrt(variance), view.floor),
                    np.nan,
                )
            else:
                spread[sl, j] = np.where(mass > 0, max(view.normal_scale, view.floor), np.nan)
        return mean, spread
