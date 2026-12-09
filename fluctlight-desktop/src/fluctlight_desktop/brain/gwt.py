"""Global Workspace Theory (GWT) precision-weighted competition and ignition broadcast."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import torch


GWT_SLOTS = [
    "PERIPHERAL_VISION",
    "FOVEAL_VISION",
    "USER_UTTERANCE",
    "INTEROCEPTION",
    "EPISODIC_RECALL",
    "SOCIAL_CONTEXT",
    "WORLD_IMAGINATION",
    "SPEECH_PROPOSAL",
]


@dataclass
class GWTBroadcast:
    winner: str
    top_slots: list[str]
    ignited: bool
    winner_prob: float
    slot_scores: dict[str, float]
    summary_tags: list[str]
    phi_proxy: float = 0.0
    effective_threshold: float = 0.22


class GlobalWorkspace:
    """8-slot workspace where sensory, memory, interoceptive, and chat signals compete by precision * salience."""

    def __init__(self, ignition_threshold: float = 0.22, top_k: int = 2) -> None:
        self.ignition_threshold = ignition_threshold
        self.top_k = top_k
        self._slot_history: deque[torch.Tensor] = deque(maxlen=32)

    @torch.no_grad()
    def _compute_phi_proxy(self) -> float:
        """Lightweight O(D^2) predictive integrated information proxy phi_s~ across the 8 GWT slots."""
        if len(self._slot_history) < 4:
            return 0.0
        hist = torch.stack(list(self._slot_history), dim=0)  # (T, 8)
        x_prev = hist[:-1]
        x_next = hist[1:]
        xp = x_prev - x_prev.mean(dim=0, keepdim=True)
        xn = x_next - x_next.mean(dim=0, keepdim=True)
        std_p = xp.std(dim=0, unbiased=False).clamp_min(1e-5)
        std_n = xn.std(dim=0, unbiased=False).clamp_min(1e-5)
        corr = (xp.T @ xn) / max(1, xp.shape[0]) / (std_p.unsqueeze(1) * std_n.unsqueeze(0))
        corr = torch.clamp(corr, -0.999, 0.999)
        # Off-diagonal predictive coupling minus self-persistence (integrated cross-slot information)
        d = corr.shape[0]
        off_mask = ~torch.eye(d, dtype=torch.bool)
        off_r2 = (corr[off_mask] ** 2).clamp(0.0, 0.99)
        # Gaussian MI proxy: -0.5 * mean(log(1 - r^2))
        phi = float((-0.5 * torch.log(1.0 - off_r2)).mean().item())
        return phi if math.isfinite(phi) else 0.0

    @torch.no_grad()
    def compete(
        self,
        vfe_z: float,
        fovea_used: bool,
        user_message_active: bool,
        fatigue: float,
        intero_err: float,
        recall_sim: float,
        novelty: float,
        app_switched: bool,
        dream_epistemic: float,
        speak_drive: float,
        viability: float = 1.0,
        competence_hint: float = 0.5,
    ) -> GWTBroadcast:
        # Pairwise (precision, salience) per slot
        candidates = {
            "PERIPHERAL_VISION": (
                0.75 + 0.25 * max(0.0, vfe_z),
                0.35 + min(0.85, max(0.0, vfe_z) * 0.45) + (0.20 if app_switched else 0.0),
            ),
            "FOVEAL_VISION": (
                1.25 if fovea_used else 0.15,
                0.85 if fovea_used else 0.05,
            ),
            "USER_UTTERANCE": (
                2.20 if user_message_active else 0.05,
                1.60 if user_message_active else 0.01,
            ),
            "INTEROCEPTION": (
                0.85 + min(0.5, intero_err * 2.0),
                0.20 + max(0.0, fatigue - 0.55) * 1.4 + min(0.4, intero_err * 2.0),
            ),
            "EPISODIC_RECALL": (
                0.90 if recall_sim > 0.22 else 0.30,
                max(0.05, recall_sim * 1.15),
            ),
            "SOCIAL_CONTEXT": (
                0.80,
                0.25 + (0.45 if app_switched else 0.0) + 0.30 * novelty,
            ),
            "WORLD_IMAGINATION": (
                0.70,
                0.15 + min(0.80, dream_epistemic * 3.0),
            ),
            "SPEECH_PROPOSAL": (
                (0.85 if speak_drive > 0.35 else 0.25) * (0.75 + 0.50 * max(0.0, min(1.0, float(competence_hint)))),
                max(0.05, speak_drive),
            ),
        }

        raw_scores = [candidates[name][0] * candidates[name][1] for name in GWT_SLOTS]
        logits = torch.tensor(raw_scores, dtype=torch.float32) * 3.0
        logits = logits - torch.max(logits)
        probs = torch.softmax(logits, dim=0)
        self._slot_history.append(probs.detach().cpu())
        phi_proxy = self._compute_phi_proxy()
        slot_scores = {name: float(probs[i].item()) for i, name in enumerate(GWT_SLOTS)}

        v = max(0.0, min(1.0, float(viability)))
        viab_penalty = 0.10 * (0.35 - v) / 0.35 if v < 0.35 else 0.0
        eff_thr = self.ignition_threshold + viab_penalty

        ranked = sorted(GWT_SLOTS, key=lambda n: slot_scores[n], reverse=True)
        winner = ranked[0]
        winner_prob = slot_scores[winner]
        ignited = winner_prob >= eff_thr
        top_slots = ranked[: self.top_k]

        tags = [f"{s}:{slot_scores[s]:.2f}" for s in top_slots]
        return GWTBroadcast(
            winner=winner,
            top_slots=top_slots,
            ignited=ignited,
            winner_prob=winner_prob,
            slot_scores=slot_scores,
            summary_tags=tags,
            phi_proxy=phi_proxy,
            effective_threshold=eff_thr,
        )
