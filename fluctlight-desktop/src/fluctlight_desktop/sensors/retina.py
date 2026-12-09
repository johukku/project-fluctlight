"""L0 frozen sensory organs (v3.5): SigLIP 2 retina and ruri-v3 Japanese text encoder.

Retina (google/siglip2-base-patch16-224, vision tower only, fp16): 224x224 -> 14x14 = 196 patch tokens (no CLS),
768-D. The image embedding is the attention-pooling head (MAP) over all tokens. v3.5 runs the *same* MAP head
over the tokens of each 4x3 grid cell (adaptive-pooling cell boundaries, padded with a key mask), so the
periphery, the 12 spatial patches and the fovea crop all live in the one text-aligned image-embedding space.
Measured on this machine: vision tower 92.9M params, 185 MiB VRAM in fp16.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import math
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


@dataclass
class RetinaPeripheral:
    z_global: torch.Tensor       # shape: (D,), float32 L2-normalized
    z_patches: torch.Tensor      # shape: (grid_rows * grid_cols, D), float32 L2-normalized


def _cell_ranges(n: int, parts: int) -> list[tuple[int, int]]:
    """adaptive_avg_pool cell boundaries: [floor(i*n/p), ceil((i+1)*n/p))."""
    return [(math.floor(i * n / parts), math.ceil((i + 1) * n / parts)) for i in range(parts)]


class FrozenRetina:
    """Frozen SigLIP 2 retina embedding the periphery, 4x3 patches and foveal crops into one space."""

    def __init__(
        self,
        model_name: str = "google/siglip2-base-patch16-224",
        device: str = "cuda",
        use_fp16: bool = True,
        input_size: int = 224,
    ) -> None:
        from transformers import SiglipVisionModel

        self.model_name = model_name
        self.device = torch.device(device)
        self.dtype = torch.float16 if (use_fp16 and self.device.type == "cuda") else torch.float32
        self.input_size = input_size
        # vision tower only: the text tower's weights are skipped at load time (~0.5 GB less VRAM)
        self.model = SiglipVisionModel.from_pretrained(model_name).to(device=self.device, dtype=self.dtype)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.dim = int(self.model.config.hidden_size)
        self.patch_size = int(self.model.config.patch_size)
        # SigLIP preprocessing (preprocessor_config.json): resize 224 bilinear, rescale 1/255, mean = std = 0.5
        self._mean = torch.tensor([0.5, 0.5, 0.5], device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        self._std = torch.tensor([0.5, 0.5, 0.5], device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        self._cell_cache: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor]] = {}

    def _preprocess(self, pil_img: Image.Image) -> torch.Tensor:
        if pil_img.size != (self.input_size, self.input_size):
            pil_img = pil_img.resize((self.input_size, self.input_size), Image.Resampling.BILINEAR)
        arr = np.asarray(pil_img.convert("RGB"), dtype=np.float32) / 255.0
        t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=self.device, dtype=torch.float32)
        return ((t - self._mean) / self._std).to(dtype=self.dtype)

    def _map_pool(self, tokens: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        """The model's own attention-pooling head over (B, L, D) tokens; pad_mask True = ignore."""
        head = self.model.head
        probe = head.probe.repeat(tokens.shape[0], 1, 1)
        h = head.attention(probe, tokens, tokens, key_padding_mask=pad_mask, need_weights=False)[0]
        h = h + head.mlp(head.layernorm(h))
        return h[:, 0]

    def _cells(self, side: int, rows: int, cols: int) -> tuple[torch.Tensor, torch.Tensor]:
        key = (side, rows, cols)
        if key not in self._cell_cache:
            idx_lists = []
            for r0, r1 in _cell_ranges(side, rows):
                for c0, c1 in _cell_ranges(side, cols):
                    idx_lists.append([r * side + c for r in range(r0, r1) for c in range(c0, c1)])
            width = max(len(x) for x in idx_lists)
            idx = torch.zeros((len(idx_lists), width), dtype=torch.long)
            pad = torch.ones((len(idx_lists), width), dtype=torch.bool)
            for i, lst in enumerate(idx_lists):
                idx[i, : len(lst)] = torch.tensor(lst)
                pad[i, : len(lst)] = False
            self._cell_cache[key] = (idx.to(self.device), pad.to(self.device))
        return self._cell_cache[key]

    @torch.inference_mode()
    def encode_peripheral(self, pil_img: Image.Image, grid_rows: int = 3, grid_cols: int = 4) -> RetinaPeripheral:
        out = self.model(pixel_values=self._preprocess(pil_img))
        tokens = out.last_hidden_state[0]  # (196, D), post-layernorm
        z_global = F.normalize(out.pooler_output[0].float(), dim=0, eps=1e-8)
        n_p = tokens.shape[0]
        side = int(math.isqrt(n_p))
        if side * side != n_p:  # pragma: no cover - fixed-resolution checkpoints always give a square grid
            return RetinaPeripheral(z_global=z_global, z_patches=z_global.unsqueeze(0).repeat(grid_rows * grid_cols, 1))
        idx, pad = self._cells(side, grid_rows, grid_cols)
        cell_tokens = tokens[idx]  # (cells, width, D)
        z_patches = F.normalize(self._map_pool(cell_tokens, pad).float(), dim=1, eps=1e-8)
        return RetinaPeripheral(z_global=z_global, z_patches=z_patches)

    @torch.inference_mode()
    def encode_fovea(self, pil_img: Image.Image) -> torch.Tensor:
        out = self.model(pixel_values=self._preprocess(pil_img))
        return F.normalize(out.pooler_output[0].float(), dim=0, eps=1e-8)


# ruri-v3 "1+3" prefix scheme (model card of cl-nagoya/ruri-v3-*, checked 2026-12-09):
#   "" semantic meaning (STS), "トピック: " classification / clustering, "検索クエリ: " / "検索文書: " retrieval
RURI_PREFIXES = {"semantic": "", "topic": "トピック: ", "query": "検索クエリ: ", "document": "検索文書: "}
E5_PREFIXES = {"semantic": "query: ", "topic": "query: ", "query": "query: ", "document": "passage: "}


class FrozenTextEncoder:
    """Frozen Japanese sentence encoder (default cl-nagoya/ruri-v3-130m, ModernBERT-Ja, mean pooling).

    encode(text, kind): kind is "semantic" | "topic" | "query" | "document"; for backward compatibility a bool
    means query (True) / document (False). fp16 inference, the embedding is returned as unit-norm float32.
    """

    def __init__(
        self,
        model_name: str = "cl-nagoya/ruri-v3-130m",
        device: str = "cuda",
        use_fp16: bool = True,
        cache_size: int = 512,
        max_length: int = 128,
    ) -> None:
        self.model_name = model_name
        self.device = torch.device(device)
        self.dtype = torch.float16 if (use_fp16 and self.device.type == "cuda") else torch.float32
        self.cache_size = cache_size
        self.max_length = max_length
        self.prefixes = E5_PREFIXES if "e5" in model_name.lower() else RURI_PREFIXES
        self._cache: OrderedDict[str, torch.Tensor] = OrderedDict()

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device=self.device, dtype=self.dtype)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.dim = int(self.model.config.hidden_size)

    @staticmethod
    def _kind(kind: bool | str) -> str:
        if isinstance(kind, bool):
            return "query" if kind else "document"
        return kind if kind in RURI_PREFIXES else "semantic"

    @torch.inference_mode()
    def encode(self, text: str, is_query: bool | str = "semantic") -> torch.Tensor:
        clean = (text or "").strip() or "empty"
        prefixed = self.prefixes[self._kind(is_query)] + clean
        if prefixed in self._cache:
            self._cache.move_to_end(prefixed)
            return self._cache[prefixed].clone()

        enc = self.tokenizer(prefixed, max_length=self.max_length, truncation=True, return_tensors="pt")
        enc = {k: v.to(self.device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
        out = self.model(**enc).last_hidden_state.float()  # (1, L, D)
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = torch.sum(out * mask, dim=1) / torch.clamp(torch.sum(mask, dim=1), min=1e-6)
        vec = F.normalize(pooled.squeeze(0), dim=0, eps=1e-8).detach()

        self._cache[prefixed] = vec
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return vec.clone()
