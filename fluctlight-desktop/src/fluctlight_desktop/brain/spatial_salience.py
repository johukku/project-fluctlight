"""Active Semantic Foveation: Spatial Salience Map, Inhibition of Return (IOR), and Fovea KL Gain (v4.0 Phase 1).

All computations are strictly IEEE FP32 under @torch.no_grad().
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any
import torch
import torch.nn.functional as F


@dataclass
class SpatialSalienceResult:
    salience_map: torch.Tensor
    semantic_prob: torch.Tensor
    pe_norm: torch.Tensor
    entropy_norm: torch.Tensor
    ior_map: torch.Tensor
    top_patch: int
    top_label: str
    top_category: str
    top_similarity: float


class SpatialSalienceMap:
    """Computes 12-patch semantic-epistemic salience with Inhibition of Return (IOR) in strict FP32."""

    def __init__(
        self,
        num_patches: int = 12,
        tau: float = 0.07,
        ior_decay: float = 0.72,
        ior_beta: float = 0.65,
        w_pe: float = 0.35,
        w_sem: float = 0.45,
        w_ent: float = 0.20,
        verify_window_ticks: int = 3,
    ) -> None:
        self.num_patches = int(num_patches)
        self.tau = float(tau)
        self.ior_decay = float(ior_decay)
        self.ior_beta = float(ior_beta)
        self.w_pe = float(w_pe)
        self.w_sem = float(w_sem)
        self.w_ent = float(w_ent)
        self.verify_window_ticks = int(verify_window_ticks)
        self.ior_map = torch.zeros(self.num_patches, dtype=torch.float32)
        self.last_verified_patch: int | None = None
        self.ticks_since_verify: int = 999

    def reset(self) -> None:
        self.ior_map.zero_()
        self.last_verified_patch = None
        self.ticks_since_verify = 999

    @torch.no_grad()
    def update_ior(self, visited_patch: int | None = None) -> torch.Tensor:
        """Decay IOR across all patches and suppress visited_patch when a saccade occurs."""
        self.ior_map.mul_(self.ior_decay)
        if visited_patch is not None and 0 <= int(visited_patch) < self.num_patches:
            self.ior_map[int(visited_patch)] = 1.0
            self.last_verified_patch = int(visited_patch)
            self.ticks_since_verify = 0
        else:
            self.ticks_since_verify = min(999, self.ticks_since_verify + 1)
        return self.ior_map.clone()

    def is_fovea_verified(self, target_patch: int | None = None) -> bool:
        if self.last_verified_patch is None:
            return False
        if self.ticks_since_verify > self.verify_window_ticks:
            return False
        if target_patch is not None and int(target_patch) != int(self.last_verified_patch):
            return False
        return True

    @torch.no_grad()
    def compute(
        self,
        patch_embeddings: torch.Tensor,
        patch_pe: torch.Tensor,
        atlas: Any | None = None,
        goal_vec: torch.Tensor | None = None,
    ) -> SpatialSalienceResult:
        """Compute 12-patch salience map combining PE, semantic relevance, anchor entropy, and IOR."""
        pe = patch_pe.detach().to(device="cpu", dtype=torch.float32).view(-1)
        n = int(pe.numel())
        if n != self.num_patches:
            self.num_patches = n
            self.ior_map = torch.zeros(n, dtype=torch.float32)

        pe_pos = torch.clamp(pe, min=0.0)
        pe_max = float(pe_pos.max().item())
        pe_norm = pe_pos / (pe_max + 1e-6) if pe_max > 1e-8 else torch.full_like(pe_pos, 1.0 / max(1, n))

        p_vecs = F.normalize(
            patch_embeddings.detach().to(device="cpu", dtype=torch.float32), p=2, dim=-1, eps=1e-8
        )
        ior_factor = torch.clamp(1.0 - self.ior_beta * self.ior_map, min=0.0)

        if atlas is not None and getattr(atlas, "active", False) and atlas.v_anchor is not None:
            anchors = atlas.v_anchor.detach().to(device="cpu", dtype=torch.float32)
            logits_a = (p_vecs @ anchors.T) / self.tau
            p_a = F.softmax(logits_a, dim=-1)
            log_k = math.log(max(2, anchors.size(0)))
            entropy_norm = -(p_a * torch.log(p_a.clamp_min(1e-8))).sum(dim=-1) / log_k

            if goal_vec is not None:
                gv = F.normalize(goal_vec.detach().to(device="cpu", dtype=torch.float32).view(-1), p=2, dim=0, eps=1e-8)
                sim_goal = (p_vecs @ gv) / self.tau
                semantic_prob = F.softmax(sim_goal, dim=0)
                sem_norm = semantic_prob / (float(semantic_prob.max().item()) + 1e-6)
                raw = self.w_pe * pe_norm + self.w_sem * sem_norm + self.w_ent * entropy_norm
            else:
                # Without a text query, use cross-patch visual distinctness as semantic salience
                sim_mat = p_vecs @ p_vecs.T
                distinct = torch.clamp(1.0 - sim_mat.mean(dim=-1), min=0.0)
                semantic_prob = F.softmax(distinct / max(self.tau, 0.05), dim=0)
                sem_norm = distinct / (float(distinct.max().item()) + 1e-6)
                raw = 0.50 * pe_norm + 0.30 * sem_norm + 0.20 * entropy_norm

            salience = torch.clamp(raw * ior_factor, min=0.0)
            top_patch = int(torch.argmax(salience).item())
            top_label, top_cat, top_sim = atlas.patch_label(p_vecs[top_patch])
        else:
            semantic_prob = torch.full((n,), 1.0 / max(1, n), dtype=torch.float32)
            entropy_norm = torch.zeros(n, dtype=torch.float32)
            salience = torch.clamp(pe_norm * ior_factor, min=0.0)
            top_patch = int(torch.argmax(salience).item())
            top_label, top_cat, top_sim = (f"区画#{top_patch}", "unknown", 0.0)

        return SpatialSalienceResult(
            salience_map=salience.to(torch.float32),
            semantic_prob=semantic_prob.to(torch.float32),
            pe_norm=pe_norm.to(torch.float32),
            entropy_norm=entropy_norm.to(torch.float32),
            ior_map=self.ior_map.clone().to(torch.float32),
            top_patch=top_patch,
            top_label=top_label,
            top_category=top_cat,
            top_similarity=float(top_sim),
        )

    @torch.no_grad()
    def compute_fovea_kl(
        self,
        patch_vec: torch.Tensor,
        fovea_vec: torch.Tensor,
        atlas: Any | None = None,
    ) -> float:
        """Compute semantic information gain D_KL(q_fovea || q_patch) in nats (strict FP32)."""
        pv = F.normalize(patch_vec.detach().to(device="cpu", dtype=torch.float32).view(-1), p=2, dim=0, eps=1e-8)
        fv = F.normalize(fovea_vec.detach().to(device="cpu", dtype=torch.float32).view(-1), p=2, dim=0, eps=1e-8)
        if atlas is not None and getattr(atlas, "active", False) and atlas.v_anchor is not None:
            anchors = atlas.v_anchor.detach().to(device="cpu", dtype=torch.float32)
            q_patch = F.softmax((pv @ anchors.T) / self.tau, dim=-1).clamp_min(1e-8)
            q_fovea = F.softmax((fv @ anchors.T) / self.tau, dim=-1).clamp_min(1e-8)
            kl = float((q_fovea * (torch.log(q_fovea) - torch.log(q_patch))).sum().item())
            return max(0.0, kl)
        return float(max(0.0, 1.0 - float(torch.dot(pv, fv).item())))
