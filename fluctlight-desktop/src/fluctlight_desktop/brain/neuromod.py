"""Three-factor Neuromodulator Gate (NE surprise, ACh precision/focus, DA preference error)."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass
class NeuromodState:
    ne: float  # Norepinephrine: surprise / novelty drive [0, 1]
    ach: float  # Acetylcholine: sensory precision / foveal focus [0, 1]
    da: float  # Dopamine: preference prediction error [-1, 1]
    plasticity_gain: float  # Third factor M(t) scaling online updates & memory writes

    def as_dict(self) -> dict[str, float]:
        return {
            "ne": round(self.ne, 4),
            "ach": round(self.ach, 4),
            "da": round(self.da, 4),
            "plasticity_gain": round(self.plasticity_gain, 4),
        }


class NeuromodulatorGate:
    """Computes third-factor M(t) modulating world-model online learning, POMDP pA, and HDC writes."""

    def __init__(self) -> None:
        self.last_state = NeuromodState(ne=0.25, ach=0.5, da=0.0, plasticity_gain=0.8)

    def compute(
        self,
        vfe_z: float,
        novelty: float,
        epistemic_uncertainty: float,
        fovea_used: bool,
        preference_pe: float = 0.0,
    ) -> NeuromodState:
        # NE rises on unexpected temporal prediction errors or high novelty
        ne = max(0.05, min(1.0, 0.25 + 0.35 * max(0.0, vfe_z) + 0.35 * max(0.0, novelty - 0.2)))

        # ACh rises when sensory focus (fovea) is active or ensemble uncertainty needs resolution
        ach = max(0.1, min(1.0, 0.35 + (0.35 if fovea_used else 0.0) + min(0.30, epistemic_uncertainty * 2.0)))

        # DA tracks user preference prediction error (positive on engagement, negative on dismissal)
        da = max(-1.0, min(1.0, float(preference_pe)))

        # Third-factor M(t): surprise + precision + |DA| gate plasticity (quiet steady state learns gently)
        raw_gain = 0.35 + 0.75 * ne + 0.35 * ach + 0.65 * abs(da)
        plasticity_gain = max(0.25, min(2.5, raw_gain))

        self.last_state = NeuromodState(
            ne=ne,
            ach=ach,
            da=da,
            plasticity_gain=plasticity_gain,
        )
        return self.last_state
