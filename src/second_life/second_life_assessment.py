"""Transparent preliminary second-life battery screening module.

Disclaimer:
    This module provides an educational, data-driven preliminary screening
    assessment based on available cycling metrics. It does NOT certify battery
    safety, diagnose internal faults, or guarantee suitability for second-life
    reuse. Real-world repurposing requires electrical, thermal, mechanical, and
    safety testing by qualified professionals.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

LABEL_CANDIDATE = "Potential candidate for further second-life evaluation"
LABEL_ASSESSMENT = "Requires further technical assessment"
LABEL_RECYCLING = "Low estimated remaining capacity; consider qualified recycling evaluation"

SAFETY_DISCLAIMER = (
    "Preliminary educational screening only. SOH and capacity estimates alone do not "
    "prove battery safety or guarantee reuse suitability. Real battery repurposing "
    "requires thorough electrical, thermal, mechanical, and safety testing by "
    "qualified professionals."
)


@dataclass(frozen=True)
class SecondLifeThresholds:
    """Configurable screening thresholds with documented educational assumptions.

    These thresholds are configurable screening heuristics—NOT universal
    industry standards. Actual second-life eligibility depends on cell
    chemistry, application duty cycle, impedance, and safety testing.
    """

    candidate_min_soh_pct: float = 80.0
    assessment_min_soh_pct: float = 70.0  # Aligns with NASA 1.4 Ah / 2.0 Ah (70%) EOL mark
    max_normal_temp_c: float = 45.0
    rapid_fade_rate_ah_per_cycle: float = 0.01
    min_rul_cycles_for_candidate: float = 30.0
    rated_capacity_ah: float = 2.0


def assess_second_life(
    estimated_soh_pct: float,
    predicted_capacity_ah: float,
    capacity_fade_pct: float,
    estimated_rul_cycles: float | None = None,
    max_temperature_c: float | None = None,
    mean_temperature_c: float | None = None,
    capacity_fade_rate_ah_per_cycle: float | None = None,
    recent_capacity_change_ah: float | None = None,
    soh_definition: str = "rated_capacity_2.0Ah",
    thresholds: SecondLifeThresholds | None = None,
) -> dict[str, Any]:
    """Generate a transparent preliminary second-life screening assessment."""
    cfg = thresholds or SecondLifeThresholds()
    predicted_soh_pct = (predicted_capacity_ah / cfg.rated_capacity_ah) * 100.0

    reasons: list[str] = []
    caution_flags: list[str] = []

    # Check non-SOH risk / trend factors first (SOH alone never determines suitability)
    if max_temperature_c is not None and not np.isnan(max_temperature_c):
        if max_temperature_c > cfg.max_normal_temp_c:
            caution_flags.append(
                f"Observed peak cell temperature ({max_temperature_c:.1f} °C) exceeded "
                f"the configured {cfg.max_normal_temp_c:.1f} °C thermal screening threshold."
            )

    if capacity_fade_rate_ah_per_cycle is not None and not np.isnan(capacity_fade_rate_ah_per_cycle):
        if capacity_fade_rate_ah_per_cycle > cfg.rapid_fade_rate_ah_per_cycle:
            caution_flags.append(
                f"Average capacity fade rate ({capacity_fade_rate_ah_per_cycle:.4f} Ah/cycle) "
                f"exceeds {cfg.rapid_fade_rate_ah_per_cycle:.4f} Ah/cycle."
            )

    if recent_capacity_change_ah is not None and not np.isnan(recent_capacity_change_ah):
        if recent_capacity_change_ah < -0.05:
            caution_flags.append(
                f"Sharp recent single-cycle capacity drop ({recent_capacity_change_ah:.4f} Ah) detected."
            )

    if estimated_rul_cycles is not None and not np.isnan(estimated_rul_cycles):
        if estimated_rul_cycles < cfg.min_rul_cycles_for_candidate:
            caution_flags.append(
                f"Estimated RUL ({estimated_rul_cycles:.1f} cycles) is below "
                f"{cfg.min_rul_cycles_for_candidate:.0f} cycles."
            )

    # Determine preliminary screening category using SOH + predicted capacity + caution flags
    effective_soh = min(estimated_soh_pct, predicted_soh_pct)

    if effective_soh < cfg.assessment_min_soh_pct:
        category = LABEL_RECYCLING
        reasons.append(
            f"Estimated health ({estimated_soh_pct:.1f}% current, {predicted_soh_pct:.1f}% "
            f"predicted next cycle) is below the {cfg.assessment_min_soh_pct:.0f}% screening cutoff."
        )
    elif effective_soh >= cfg.candidate_min_soh_pct and not caution_flags:
        category = LABEL_CANDIDATE
        reasons.append(
            f"Estimated health ({estimated_soh_pct:.1f}% current, {predicted_soh_pct:.1f}% "
            f"predicted next cycle) is >= {cfg.candidate_min_soh_pct:.0f}% with no elevated "
            "thermal or rapid-fade flags in available cycling data."
        )
    else:
        category = LABEL_ASSESSMENT
        if effective_soh >= cfg.candidate_min_soh_pct:
            reasons.append(
                f"Estimated health is >= {cfg.candidate_min_soh_pct:.0f}% "
                f"({estimated_soh_pct:.1f}%), but additional screening flags were triggered."
            )
        else:
            reasons.append(
                f"Estimated health ({estimated_soh_pct:.1f}% current, {predicted_soh_pct:.1f}% "
                f"predicted) falls in the {cfg.assessment_min_soh_pct:.0f}%–"
                f"{cfg.candidate_min_soh_pct:.0f}% intermediate band."
            )

    reasons.extend(caution_flags)

    # Trend descriptor
    if capacity_fade_rate_ah_per_cycle is None or np.isnan(capacity_fade_rate_ah_per_cycle):
        degradation_trend = "Unavailable (insufficient cycle history)"
    elif capacity_fade_rate_ah_per_cycle > cfg.rapid_fade_rate_ah_per_cycle:
        degradation_trend = f"Accelerated fade ({capacity_fade_rate_ah_per_cycle:.4f} Ah/cycle)"
    elif capacity_fade_rate_ah_per_cycle > 0:
        degradation_trend = f"Gradual fade ({capacity_fade_rate_ah_per_cycle:.4f} Ah/cycle)"
    else:
        degradation_trend = "Stable / no net fade observed yet"

    return {
        "estimated_soh_pct": round(float(estimated_soh_pct), 2),
        "soh_definition": soh_definition,
        "predicted_capacity_ah": round(float(predicted_capacity_ah), 4),
        "predicted_soh_pct": round(float(predicted_soh_pct), 2),
        "capacity_fade_pct": round(float(capacity_fade_pct), 2),
        "estimated_rul_cycles": (
            round(float(estimated_rul_cycles), 1)
            if estimated_rul_cycles is not None and not np.isnan(estimated_rul_cycles)
            else None
        ),
        "degradation_trend": degradation_trend,
        "temperature_summary": {
            "mean_c": (
                round(float(mean_temperature_c), 2)
                if mean_temperature_c is not None and not np.isnan(mean_temperature_c)
                else None
            ),
            "max_c": (
                round(float(max_temperature_c), 2)
                if max_temperature_c is not None and not np.isnan(max_temperature_c)
                else None
            ),
        },
        "category": category,
        "explanation": " ".join(reasons),
        "reasons": reasons,
        "thresholds_used": asdict(cfg),
        "limitations": [
            "Screening thresholds are configurable heuristics, not universal safety standards.",
            "Cycling capacity and temperature alone cannot detect internal shorts, swelling, or mechanical damage.",
            "RUL estimates have limited cross-cell accuracy (~18 cycles MAE on NASA test data) and depend on operating conditions.",
        ],
        "disclaimer": SAFETY_DISCLAIMER,
    }


if __name__ == "__main__":
    sample_cases = [
        ("Healthy early cell", dict(estimated_soh_pct=92.8, predicted_capacity_ah=1.84, capacity_fade_pct=7.2, estimated_rul_cycles=120.0, max_temperature_c=38.9, mean_temperature_c=32.5, capacity_fade_rate_ah_per_cycle=0.003)),
        ("High SOH but hot cell", dict(estimated_soh_pct=86.0, predicted_capacity_ah=1.71, capacity_fade_pct=14.0, estimated_rul_cycles=45.0, max_temperature_c=52.0, mean_temperature_c=43.0, capacity_fade_rate_ah_per_cycle=0.004)),
        ("Degraded EOL cell", dict(estimated_soh_pct=66.3, predicted_capacity_ah=1.31, capacity_fade_pct=33.7, estimated_rul_cycles=None, max_temperature_c=39.5, mean_temperature_c=33.0, capacity_fade_rate_ah_per_cycle=0.0032)),
    ]
    for title, params in sample_cases:
        res = assess_second_life(**params)
        print(f"=== {title} ===")
        print(f"Category: {res['category']}")
        print(f"Reason:   {res['explanation']}\n")
