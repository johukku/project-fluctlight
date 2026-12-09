"""Windows screen capture sensor producing 224x224 peripheral & foveal images plus patch boxes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
import mss
import numpy as np
from PIL import Image, ImageGrab


@dataclass
class PatchBox:
    index: int
    row: int
    col: int
    left: int
    top: int
    width: int
    height: int

    @property
    def norm_center(self) -> Tuple[float, float]:
        return (self.col + 0.5, self.row + 0.5)


@dataclass
class PeripheralFrame:
    peripheral_image: Image.Image  # 224x224 RGB for L0 FrozenRetina
    patch_boxes: list[PatchBox]
    monitor_rect: dict[str, int]
    frame_diff_mean: float
    capture_ok: bool = True


class ScreenSensor:
    """Thread-safe Windows screen sensor using mss.MSS with ImageGrab and locked-screen fallback."""

    def __init__(
        self,
        grid_cols: int = 4,
        grid_rows: int = 3,
        peripheral_size: int = 224,
        fovea_size: int = 224,
        monitor_index: int = 1,
    ) -> None:
        self.grid_cols = grid_cols
        self.grid_rows = grid_rows
        self.peripheral_size = peripheral_size
        self.fovea_size = fovea_size
        self.monitor_index = monitor_index
        self._prev_rgb: np.ndarray | None = None

    def _mss_factory(self):
        return mss.MSS() if hasattr(mss, "MSS") else mss.mss()

    def _select_monitor(self, sct) -> dict[str, int]:
        monitors = sct.monitors
        idx = self.monitor_index if 0 <= self.monitor_index < len(monitors) else (1 if len(monitors) > 1 else 0)
        return dict(monitors[idx])

    def capture_peripheral(self) -> PeripheralFrame:
        mon = {"left": 0, "top": 0, "width": 1920, "height": 1080}
        img: Image.Image | None = None
        capture_ok = True
        try:
            with self._mss_factory() as sct:
                mon = self._select_monitor(sct)
                raw = sct.grab(mon)
                img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
        except Exception:
            try:
                bbox = (
                    int(mon["left"]),
                    int(mon["top"]),
                    int(mon["left"]) + int(mon["width"]),
                    int(mon["top"]) + int(mon["height"]),
                )
                img = ImageGrab.grab(bbox=bbox, all_screens=True).convert("RGB")
            except Exception:
                capture_ok = False
                img = Image.new("RGB", (self.peripheral_size, self.peripheral_size), (12, 16, 26))

        small_img = img.resize((self.peripheral_size, self.peripheral_size), Image.Resampling.BILINEAR)
        rgb = np.asarray(small_img, dtype=np.float32) / 255.0

        if self._prev_rgb is not None and self._prev_rgb.shape == rgb.shape:
            frame_diff_mean = float(np.mean(np.abs(rgb - self._prev_rgb)))
        else:
            frame_diff_mean = 0.0
        self._prev_rgb = rgb

        mon_w = int(mon["width"])
        mon_h = int(mon["height"])
        mon_l = int(mon["left"])
        mon_t = int(mon["top"])

        boxes: list[PatchBox] = []
        idx = 0
        for r in range(self.grid_rows):
            box_top = mon_t + int(r * mon_h / self.grid_rows)
            box_bottom = mon_t + int((r + 1) * mon_h / self.grid_rows)
            for c in range(self.grid_cols):
                box_left = mon_l + int(c * mon_w / self.grid_cols)
                box_right = mon_l + int((c + 1) * mon_w / self.grid_cols)
                boxes.append(
                    PatchBox(
                        index=idx,
                        row=r,
                        col=c,
                        left=box_left,
                        top=box_top,
                        width=max(1, box_right - box_left),
                        height=max(1, box_bottom - box_top),
                    )
                )
                idx += 1

        return PeripheralFrame(
            peripheral_image=small_img,
            patch_boxes=boxes,
            monitor_rect=mon,
            frame_diff_mean=frame_diff_mean,
            capture_ok=capture_ok,
        )

    def capture_fovea(self, patch_box: PatchBox) -> Image.Image:
        """Capture high-resolution foveal crop resized to (fovea_size, fovea_size) for the SigLIP 2 retina."""
        region = {
            "left": patch_box.left,
            "top": patch_box.top,
            "width": patch_box.width,
            "height": patch_box.height,
        }
        try:
            with self._mss_factory() as sct:
                raw = sct.grab(region)
                crop = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
        except Exception:
            try:
                bbox = (
                    region["left"],
                    region["top"],
                    region["left"] + region["width"],
                    region["top"] + region["height"],
                )
                crop = ImageGrab.grab(bbox=bbox, all_screens=True).convert("RGB")
            except Exception:
                crop = Image.new("RGB", (self.fovea_size, self.fovea_size), (12, 16, 26))

        return crop.resize((self.fovea_size, self.fovea_size), Image.Resampling.BICUBIC)
