"""Outlier shard damping/quarantine, missing-measurement review gating, CSI5* preservation."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

from arena_turf_opt.paddock_feed.contracts import PaddockObservation
from arena_turf_opt.sand_rescale.contracts import RescaledSample

from .contracts import (
    SAFETY_CRITICAL_FIELDS,
    ArbiterBatchReport,
    ArenaSafetyBounds,
    RecordArbiterVerdict,
)

_DEFAULT_SENTINELS: tuple[float, ...] = (-999.0, -9999.0, 99999.0)
PENDING_REVIEW_REASON = "missing_measurement_pending_review"


class HoofArbiterService:
    """Arbitrates physical footing safety while protecting legitimate CSI5* long-tail arenas.

    Fault or missing safety-critical probe readings (缺测) never serve as a release
    basis: the record is held back as pending review (待复核) with zero effective
    weight instead of being released as nominal/damped or misjudged as an anomaly.
    Quarantine decisions may only rest on physically present anomalous evidence.
    """

    def __init__(
        self,
        bounds: ArenaSafetyBounds | None = None,
        sentinel_values: Sequence[float] = _DEFAULT_SENTINELS,
    ) -> None:
        self._bounds = bounds or ArenaSafetyBounds()
        self._sentinel_values = tuple(float(v) for v in sentinel_values)

    @property
    def bounds(self) -> ArenaSafetyBounds:
        return self._bounds

    @staticmethod
    def _present_float(value: float | None) -> float | None:
        if value is None or isinstance(value, bool):
            return None
        fval = float(value)
        return fval if math.isfinite(fval) else None

    def _is_fault_raw(self, value: float | None) -> bool:
        fval = self._present_float(value)
        if fval is None:
            return True
        return any(abs(fval - s) <= 1e-9 * max(1.0, abs(s)) for s in self._sentinel_values)

    def _missing_safety_fields(
        self, obs: PaddockObservation, sample: RescaledSample | None
    ) -> frozenset[str]:
        if sample is not None and sample.missing_mask:
            return frozenset(
                fname for fname in SAFETY_CRITICAL_FIELDS if sample.missing_mask.get(fname, False)
            )
        return frozenset(
            fname for fname in SAFETY_CRITICAL_FIELDS if self._is_fault_raw(getattr(obs, fname))
        )

    def _verdict(
        self, obs: PaddockObservation, trust: float, quarantined: bool, csi5: bool,
        reason: str, pending: bool = False,
    ) -> RecordArbiterVerdict:
        eff = 0.0 if (quarantined or pending) else round(obs.sample_weight * trust, 6)
        return RecordArbiterVerdict(
            obs.record_id, obs.shard_id, obs.event_tier, round(trust, 6), eff,
            quarantined, csi5, reason, pending,
        )

    def _pending(self, obs: PaddockObservation) -> RecordArbiterVerdict:
        return self._verdict(obs, 0.0, False, False, PENDING_REVIEW_REASON, pending=True)

    def evaluate_record(
        self, obs: PaddockObservation, sample: RescaledSample | None = None
    ) -> RecordArbiterVerdict:
        b = self._bounds
        missing = self._missing_safety_fields(obs, sample)

        moisture = None if "moisture_pct" in missing else self._present_float(obs.moisture_pct)
        drain = None if "drain_mmh" in missing else self._present_float(obs.drain_mmh)
        rebound = None if "rebound_kn" in missing else self._present_float(obs.rebound_kn)
        shear = None if "shear_mpa" in missing else self._present_float(obs.shear_mpa)

        is_waterlogged = (
            moisture is not None and drain is not None
            and moisture >= b.waterlog_moisture_pct and drain <= b.waterlog_min_drain_mmh
        )
        is_compacted = shear is not None and shear >= b.compaction_shear_max_mpa
        has_extreme = bool(sample and any(sample.extreme_mask.values()))

        if is_waterlogged:
            tag = "waterlogged_compacted_quarantine" if is_compacted else "waterlogged_quarantine"
            return self._verdict(obs, b.quarantine_trust_weight, True, False, tag)

        if rebound is not None and rebound >= b.drop_hammer_spike_kn:
            in_csi5 = (
                not missing
                and obs.event_tier in b.protected_event_tiers
                and rebound <= b.csi5_rebound_ceiling_kn
                and drain is not None and drain >= b.csi5_min_drain_mmh
                and moisture is not None and moisture <= b.csi5_max_moisture_pct
                and not is_compacted
                and not has_extreme
            )
            if in_csi5:
                span = max(1.0, b.csi5_rebound_ceiling_kn - b.drop_hammer_spike_kn)
                trust = max(b.csi5_min_trust_floor, b.normal_trust_weight - 0.2 * (rebound - b.drop_hammer_spike_kn) / span)
                return self._verdict(obs, trust, False, True, "csi5_high_rebound_preserved")
            if rebound > b.csi5_rebound_ceiling_kn or has_extreme:
                return self._verdict(obs, b.quarantine_trust_weight, True, False, "drop_hammer_spike_quarantine")
            if missing:
                return self._pending(obs)
            return self._verdict(obs, b.damped_trust_weight, False, False, "drop_hammer_spike_damped")

        if is_compacted or has_extreme:
            if missing:
                return self._pending(obs)
            reason = "compaction_damped" if is_compacted else "extreme_sensor_damped"
            return self._verdict(obs, b.damped_trust_weight, False, False, reason)

        if missing:
            return self._pending(obs)

        return self._verdict(obs, b.normal_trust_weight, False, False, "nominal")

    def arbitrate_batch(
        self,
        observations: Sequence[PaddockObservation],
        rescaled_samples: Sequence[RescaledSample] | None = None,
        shard_quarantine_ratio: float = 0.5,
    ) -> ArbiterBatchReport:
        sample_by_id: Mapping[str, RescaledSample] = (
            {s.record_id: s for s in rescaled_samples} if rescaled_samples else {}
        )
        initial: dict[str, RecordArbiterVerdict] = {}
        shard_totals: dict[str, int] = {}
        shard_bad: dict[str, int] = {}

        for obs in observations:
            if obs.is_padding or obs.sample_weight <= 0.0:
                continue
            v = self.evaluate_record(obs, sample_by_id.get(obs.record_id))
            initial[obs.record_id] = v
            if v.pending_review:
                # Unverified records are neither evidence against their shard nor releasable.
                continue
            shard_totals[obs.shard_id] = shard_totals.get(obs.shard_id, 0) + 1
            if v.quarantined or v.reason.endswith("_damped"):
                shard_bad[obs.shard_id] = shard_bad.get(obs.shard_id, 0) + 1

        # CSI5* protection is strictly per-record: a protected venue inside a corrupted
        # shard never whitelists the shard's remaining unverified records.
        quarantined_shards = tuple(
            sid for sid in sorted(shard_totals)
            if shard_totals[sid] > 0
            and (shard_bad.get(sid, 0) / shard_totals[sid]) >= shard_quarantine_ratio
        )
        q_set = set(quarantined_shards)
        final_verdicts: dict[str, RecordArbiterVerdict] = {}
        damped_ids: list[str] = []
        protected_ids: list[str] = []
        pending_ids: list[str] = []
        quarantined_count = active_count = 0

        for rid in sorted(initial):
            v = initial[rid]
            if v.shard_id in q_set and not v.csi5_protected and not v.pending_review:
                v = RecordArbiterVerdict(
                    v.record_id, v.shard_id, v.event_tier, self._bounds.quarantine_trust_weight,
                    0.0, True, False, f"shard_quarantined:{v.reason}",
                )
            final_verdicts[rid] = v
            if v.pending_review:
                pending_ids.append(rid)
            elif v.quarantined or v.effective_weight <= 0.0:
                quarantined_count += 1
            else:
                active_count += 1
                if v.trust_weight < self._bounds.normal_trust_weight and not v.csi5_protected:
                    damped_ids.append(rid)
                if v.csi5_protected:
                    protected_ids.append(rid)

        return ArbiterBatchReport(
            final_verdicts, quarantined_shards, tuple(sorted(damped_ids)),
            tuple(sorted(protected_ids)), quarantined_count, active_count,
            tuple(sorted(pending_ids)),
        )
