"""PySide6 offscreen UI smoke test for Mini-Fluctlight Desktop v3.5.

Builds the real overlay (orb, speech bubble, chat panel, 4-tab HUD, tray menu) on Qt's offscreen platform and
drives it end to end:
  * brain ticks on synthetic frames + one real screen-capture tick through the overlay's own timer slot
  * gaze scan (reticle), autonomous speech and a chat round-trip through a MOCK language model whose
    off-topic sentences the E5 guard must replace with the brain's own words
  * HUD tabs: live / growth (metrics.jsonl) / values A・C / memory explorer (keyword + E5→HDC search,
    protect, refusal to delete protected, confirm dialog "No", delete)
  * orb speaking pulse and nap sleep animation, nap consolidation, and the "おやすみ" exit path
  * v3.5: "teach me" concept flow through the real chat panel (unknown screen -> question -> user's
    explanation -> LEARNED_CONCEPT reply -> recognised on revisit, listed in the memory tab),
    single-instance lock (test mutex name)
  * v3.5: no TTS / VOICEVOX anywhere (tray, HUD); the orb's speaking pulse follows the speech bubble

Nothing outside a temp dir is written (deleted at the end); widget grabs stay in memory.
Prints latency (ms) and peak VRAM (MB).

  uv run python scripts/ui_smoke.py            # full smoke (~15 ticks)
  uv run python scripts/ui_smoke.py --dry-run  # 3 ticks, build UI, grab each tab; metrics/checkpoint not written
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import argparse
from dataclasses import replace
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

from PIL import Image, ImageDraw
import torch
from PySide6.QtWidgets import QApplication, QMessageBox, QPushButton, QScrollArea

from fluctlight_desktop.brain.engine import MiniFluctlightEngine
from fluctlight_desktop.brain.precision import configure_strict_fp32
from fluctlight_desktop.config import load_config
from fluctlight_desktop.sensors.context import DesktopContext
from fluctlight_desktop.ui import telemetry_hud
from fluctlight_desktop.ui.overlay import FluctlightOverlayApp
from fluctlight_desktop.voice.diagnostics import run_diagnostics
from fluctlight_desktop.voice.guard import SpeechGuard, make_guard
from fluctlight_desktop.single_instance import check_instance
from fluctlight_desktop.voice.local_vlm import LocalVLMAdapter

OFF_TOPIC = "そういえば今日の夕飯はカレーにしようよ！"


class MockVLM(LocalVLMAdapter):
    """Stands in for Ollama: always answers with an off-topic sentence (no network, no VRAM)."""

    def probe_backend(self, force: bool = False) -> str:
        self._detected_backend = "mock"
        return "mock"

    def _chat(self, *a: Any, **k: Any) -> str:
        time.sleep(0.05)  # some latency so the worker thread really runs concurrently
        return f"<think>…</think>{OFF_TOPIC}"

    def status_text(self) -> str:
        return "mock VLM (smoke test)"


def _img(bg: tuple[int, int, int], box: tuple[int, int, int], pos: tuple[int, int], layout: int = 0) -> Image.Image:
    """Synthetic 'screens' with different layouts (SigLIP 2 embeds meaning: plain colour fields all look alike)."""
    img = Image.new("RGB", (640, 400), bg)
    d = ImageDraw.Draw(img)
    fg = tuple(255 - c for c in bg)
    if layout == 1:  # code editor
        for i, y in enumerate(range(10, 400, 16)):
            d.line([(16 + 30 * (i % 4), y), (150 + 60 * ((i * 7) % 5), y)], fill=(120, 200, 140), width=4)
    elif layout == 2:  # document
        for y in range(14, 400, 13):
            if (y // 13) % 6 != 5:
                d.line([(30, y), (610 - (y * 13) % 90, y)], fill=fg, width=3)
    elif layout == 3:  # spreadsheet grid
        for x in range(0, 640, 90):
            d.line([(x, 0), (x, 400)], fill=fg, width=1)
        for y in range(0, 400, 24):
            d.line([(0, y), (640, y)], fill=fg, width=1)
    elif layout == 4:  # 3D scene
        for y in range(400):
            d.line([(0, y), (640, y)], fill=(bg[0] + y // 10, bg[1] + y // 14, min(255, bg[2] + y // 6)))
        for cx, cy, r in ((140, 270, 50), (420, 210, 75), (540, 320, 32)):
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(200, 200, 210), outline=(40, 40, 40))
    d.rectangle([pos[0], pos[1], pos[0] + 120, pos[1] + 90], fill=box, outline=(255, 255, 255), width=3)
    d.line([(0, 200), (640, 200)], fill=(180, 180, 200), width=2)
    return img


def _ctx(app: str = "Code.exe", title: str = "engine.py", idle: float = 1.0, switched: bool = False) -> DesktopContext:
    return DesktopContext(app_name=app, window_title=title, idle_seconds=idle, hour_of_day=14, app_switched=switched)


class Smoke:
    def __init__(self, qt: QApplication) -> None:
        self.qt = qt
        self.results: list[tuple[bool, str, str]] = []

    def pump(self, cond: Callable[[], bool] | None = None, timeout: float = 10.0, min_sec: float = 0.0) -> bool:
        t0 = time.perf_counter()
        while True:
            self.qt.processEvents()
            el = time.perf_counter() - t0
            if el >= min_sec and (cond is None or cond()):
                return True
            if el > timeout:
                return False
            time.sleep(0.01)

    def check(self, name: str, fn: Callable[[], str]) -> None:
        t0 = time.perf_counter()
        try:
            msg = fn()
            self.results.append((True, name, f"{msg} ({(time.perf_counter() - t0) * 1000:.0f} ms)"))
        except Exception as exc:  # noqa: BLE001 - report every failure, keep going
            import traceback

            tb = traceback.format_exc(limit=3).strip().splitlines()[-3:]
            self.results.append((False, name, f"{type(exc).__name__}: {exc} | {' / '.join(tb)}"))


def grab_ok(w: Any) -> tuple[int, int]:
    pm = w.grab()  # rendered in memory, never saved
    assert not pm.isNull() and pm.width() > 0 and pm.height() > 0, "empty grab"
    return pm.width(), pm.height()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--dry-run", action="store_true", help="3 ticks + UI build + tab grabs; no metrics/checkpoint writes")
    ap.add_argument("--ticks", type=int, default=12)
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    tmp = Path(tempfile.mkdtemp(prefix="fluct_ui_"))
    cfg = load_config(args.config)
    cfg.runtime.state_path = str(tmp / "state.pt")
    cfg.memory.concept_warmup_ticks = 1  # the start-up warm-up itself is checked in verify_brain t22
    cfg.runtime.metrics_path = str(tmp / "metrics.jsonl")
    cfg.ui.start_hud_open = True

    prec = configure_strict_fp32(seed=cfg.runtime.seed, requested_device=cfg.runtime.device)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    print(f"[Precision] device={prec.device} ({prec.device_name}) fp32_mode={prec.fp32_mode} | "
          f"QPA={os.environ['QT_QPA_PLATFORM']} | temp={tmp}")

    qt = QApplication(sys.argv)
    qt.setQuitOnLastWindowClosed(False)
    sm = Smoke(qt)

    engine = MiniFluctlightEngine(cfg=cfg, device=prec.device, metrics_enabled=not args.dry_run)
    wake = engine.load_checkpoint(apply_sleep_dt=False, archive_on_mismatch=False)
    voice = MockVLM(enabled=True, model=cfg.voice.model, intent_extraction="auto", probe_on_init=False)
    voice.probe_backend()
    guard = make_guard(engine.text_encoder.encode, cfg.voice)
    diags = run_diagnostics(cfg, check_gpu=True)

    ov = FluctlightOverlayApp(app=qt, cfg=cfg, engine=engine, voice=voice, wake_report=wake,
                              guard=guard, diagnostics=diags)
    ov.start()
    ov.tick_timer.stop()  # the smoke test drives the brain itself
    ov.autosave_timer.stop()
    sm.pump(min_sec=0.1)

    imgs = [
        _img((20, 30, 50), (240, 80, 60), (60, 50), layout=1),
        _img((200, 210, 220), (30, 120, 220), (420, 260), layout=2),
        _img((45, 110, 75), (255, 220, 40), (300, 40), layout=3),
    ]
    lat_brain: list[float] = []
    lat_ui: list[float] = []

    def run_ticks(n: int) -> str:
        for k in range(n):
            img = imgs[0] if k < n // 2 else imgs[1 + k % 2]
            t = engine.tick(synthetic_image=img, synthetic_context=_ctx(idle=1.0 if k < n - 2 else 30.0), allow_nap=False)
            lat_brain.append(t.latency_ms)
            t0 = time.perf_counter()
            ov._handle_telemetry(t)
            sm.pump()
            lat_ui.append((time.perf_counter() - t0) * 1000.0)
            if k == 0:
                print(f"[Shapes] {t.shapes}")
        assert ov._last_telemetry is not None and len(lat_brain) == n
        return f"{n} ticks, last act={ov._last_telemetry.action}, mem={engine.memory.episodes_hv.shape[0]}"

    n_ticks = 3 if args.dry_run else max(4, args.ticks)
    sm.check("wake_and_diagnostics", lambda: (
        f"wake loaded={wake.get('loaded')}, chat has diag summary="
        f"{'診断' in ov.chat_panel.history.toPlainText() or 'Ollama' in ov.chat_panel.history.toPlainText()}, "
        f"orb visible={ov.orb.isVisible()}, hud visible={ov.hud.isVisible()}"))
    sm.check("brain_ticks_synthetic", lambda: run_ticks(n_ticks))

    def tabs_and_grabs() -> str:
        sizes = {}
        if not args.dry_run:
            rows = engine.flush_metrics(close_window=True)
            assert rows >= 1, "metrics flush wrote nothing"
        for idx in range(ov.hud.tabs.count()):
            ov.hud.tabs.setCurrentIndex(idx)
            sm.pump(min_sec=0.05)
            sizes[ov.hud.tabs.tabText(idx)] = grab_ok(ov.hud)
        if not args.dry_run:
            s = ov.hud.growth.last_summary
            assert s.get("rows", 0) >= 1 and s.get("apps"), "growth tab shows no data"
        for w in (ov.orb, ov.chat_panel, ov.bubble):
            grab_ok(w)
        return f"tabs={list(sizes)} HUD grab={next(iter(sizes.values()))}, orb/chat/bubble grabbed"

    sm.check("hud_tabs_render", tabs_and_grabs)

    def v41_hud_and_chat_refresh() -> str:
        # 1. Version, tab titles, and QScrollArea presence
        assert "v4.1" in ov.hud.windowTitle(), ov.hud.windowTitle()
        assert "v4.1" in ov.hud.lbl_header.text(), ov.hud.lbl_header.text()
        tab_names = [ov.hud.tabs.tabText(i) for i in range(ov.hud.tabs.count())]
        assert tab_names == [
            "ライブ (Live)",
            "成長 (Growth)",
            "価値観 (Values: A・C)",
            "記憶 (Memory)",
        ], tab_names
        assert len(ov.hud.live.findChildren(QScrollArea)) >= 1, "LiveTab missing QScrollArea"
        assert len(ov.hud.growth.findChildren(QScrollArea)) >= 1, "GrowthTab missing QScrollArea"
        assert len(ov.hud.values.findChildren(QScrollArea)) >= 1, "ValuesTab missing QScrollArea"

        # 2. Bilingual meters (8) and v4.0 brain core metrics (10)
        expected_meters = {
            "arousal": "覚醒 (Arousal)",
            "curiosity": "好奇心 (Curiosity)",
            "fatigue": "疲労 (Fatigue)",
            "stability": "安定 (Stability)",
            "valence": "快-不快 (Valence)",
            "viability": "生存性 (Viability)",
            "flow": "没頭 (Flow)",
            "struggle": "苦戦 (Struggle)",
        }
        for k, expected_lbl in expected_meters.items():
            assert k in ov.hud.live.bars, f"missing meter {k}"
            assert ov.hud.live.bar_labels[k].text() == expected_lbl, ov.hud.live.bar_labels[k].text()
        assert len(ov.hud.live.core_metric_values) == 10, len(ov.hud.live.core_metric_values)
        assert "因果エッジ" in ov.hud.explorer.lbl_causal_self.text()
        assert "自己信頼度" in ov.hud.explorer.lbl_causal_self.text()

        # 3. Active Influences card dynamic badge activation & causal summary
        base_t = ov._last_telemetry
        assert base_t is not None
        probe_t = replace(
            base_t,
            flow_score=0.78,
            struggle_score=0.62,
            fovea_verified=False,
            action="SACCADE_ZOOM",
            unknown_score=0.58,
            think_depth=3,
            bpc_ood_energy=0.88,
            viability=0.38,
            gwt_ignited=True,
            elig_dw_max=0.012,
            napped=True,
            effective_interrupt_cost=1.24,
            gaze_target_label="コードエディタ",
        )
        ov.hud.tabs.setCurrentWidget(ov.hud.live)
        ov.hud.update_telemetry(probe_t, "mock")
        sm.pump(min_sec=0.05)
        card = ov.hud.live.influences_card
        assert len(card.active_badge_keys) == 9, card.active_badge_keys
        summary_txt = card.lbl_causal_summary.text()
        assert "0.78" in summary_txt and "1.24" in summary_txt, summary_txt
        assert "話したい力" in card.lbl_force_summary.text() and "控える力" in card.lbl_force_summary.text()
        grab_ok(ov.hud)
        # Restore real telemetry
        ov.hud.update_telemetry(base_t, "mock")

        # 4. ChatPanel v4.1 size, live status bar, and meta footer badges
        assert ov.chat_panel.width() >= 440 and ov.chat_panel.height() >= 580, (
            ov.chat_panel.width(), ov.chat_panel.height()
        )
        ov.chat_panel.update_status(probe_t)
        assert "没頭中" in ov.chat_panel.lbl_status.text(), ov.chat_panel.lbl_status.text()
        assert "コードエディタ" in ov.chat_panel.lbl_gaze_status.text(), ov.chat_panel.lbl_gaze_status.text()
        ov.chat_panel.append_agent(
            "テスト応答です。",
            meta={"backend_used": "ollama", "model": "qwen3-vl:8b-instruct", "act": "OFFER_INSIGHT", "latency_ms": 142.0},
        )
        assert "8B VLM" in ov.chat_panel._last_meta_summary and "気づき共有" in ov.chat_panel._last_meta_summary
        ov.chat_panel.append_agent(
            "ガード代替のテストです。",
            meta={"backend_used": "ollama->guarded", "guard_replaced": True, "guard_reason": "off_topic", "act": "SMALLTALK", "latency_ms": 88.0},
        )
        assert "ガード代替 (off_topic)" in ov.chat_panel._last_meta_summary
        ov.chat_panel.append_agent(
            "記憶がありません。",
            meta={"source": "abstain", "act": "ABSTAIN_UNKNOWN", "latency_ms": 12.0},
        )
        assert "記憶なし即決" in ov.chat_panel._last_meta_summary
        grab_ok(ov.chat_panel)
        return "v4.1 HUD scroll/cards/9 badges/8 meters/10 core metrics + ChatPanel status & meta tags OK"

    sm.check("v41_hud_and_chat_refresh", v41_hud_and_chat_refresh)

    if not args.dry_run:
        def real_capture_tick() -> str:
            n0 = len(engine.memory.episodes_meta)
            ov._on_brain_tick()  # same slot the 1.5 s timer calls: real screen capture + window context
            sm.pump()
            t = ov._last_telemetry
            assert t is not None and len(engine.memory.episodes_meta) >= n0
            lat_brain.append(t.latency_ms)
            return f"capture_ok={t.capture_ok}, app={t.app_name!r}, latency={t.latency_ms:.1f} ms"

        def scan_reticle() -> str:
            ov.force_scan()
            sm.pump(min_sec=0.05)
            t = ov._last_telemetry
            assert t.action == "SACCADE_ZOOM", t.action
            assert ov.reticle.isVisible() == bool(ov._show_reticle)
            return f"forced SACCADE_ZOOM on patch #{t.target_patch}, reticle visible={ov.reticle.isVisible()}"

        def speech_guarded() -> str:
            c0 = ov.guard_stats["checked"]
            r0 = ov.guard_stats["rejected"]
            ov.force_speak()
            assert sm.pump(lambda: ov.guard_stats["checked"] > c0, timeout=20), "voice worker never finished"
            assert ov.guard_stats["rejected"] == r0 + 1, "off-topic mock sentence was not replaced"
            assert OFF_TOPIC not in ov.bubble._text and ov.bubble._text, ov.bubble._text
            assert ov.orb.is_speaking, "text-only speaking pulse missing"
            return f"act={ov._last_telemetry.action}, bubble='{ov.bubble._text[:30]}…', orb speaking"

        chat_ms: list[float] = []

        def chat(text: str, expect_intent: str) -> str:
            c0 = ov.guard_stats["checked"]
            ov.chat_panel.input_box.setText(text)
            t0 = time.perf_counter()
            ov.chat_panel.btn_send.click()  # real submit path: append_user -> signal -> on_user_chat
            assert sm.pump(lambda: ov.guard_stats["checked"] > c0, timeout=20), "chat reply never arrived"
            chat_ms.append((time.perf_counter() - t0) * 1000.0)
            hist = ov.chat_panel.history.toPlainText()
            assert f"理解: {expect_intent}" in hist, hist[-300:]
            assert OFF_TOPIC not in ov.bubble._text
            return f"'{text}' → {expect_intent}, reply='{ov.bubble._text[:28]}…' ({chat_ms[-1]:.0f} ms round-trip)"

        def explorer() -> str:
            ex = ov.hud.explorer
            mem = engine.memory
            ov.hud.tabs.setCurrentWidget(ex)
            sm.pump(min_sec=0.05)
            n = len(mem.episodes_meta)
            assert ex.table.rowCount() == min(n, 500)
            ex.mode.setCurrentIndex(0)
            ex.search_box.setText("Chat")
            ex.search()
            n_kw = ex.table.rowCount()
            assert n_kw >= 1, "keyword search found no [Chat:...] episode"
            ex.mode.setCurrentIndex(1)
            ex.search_box.setText("画面に何が映っているか聞かれた")
            ex.search()
            n_sim = ex.table.rowCount()
            assert n_sim >= 1 and ex.table.item(0, 7).text() != ""
            ex.search_box.setText("")
            ex.refresh()
            ex.table.selectRow(0)
            uid = ex.selected_uid()
            assert uid is not None
            ex.toggle_protect()
            ex.table.selectRow(0)
            assert mem.episodes_meta[mem._index_of(uid)].get("protected")
            assert ex.delete_selected(confirm=False) is False and len(mem.episodes_meta) == n, "protected was deleted"
            ex.table.selectRow(0)
            ex.toggle_protect()
            ex.table.selectRow(0)
            orig = telemetry_hud.QMessageBox.question
            telemetry_hud.QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.StandardButton.No)
            try:
                assert ex.delete_selected(confirm=True) is False and len(mem.episodes_meta) == n, "'No' still deleted"
            finally:
                telemetry_hud.QMessageBox.question = orig
            ex.table.selectRow(0)
            assert ex.delete_selected(confirm=False) is True and len(mem.episodes_meta) == n - 1
            assert mem._index_of(uid) is None
            grab_ok(ov.hud)
            return f"{n} episodes, keyword hits={n_kw}, ruri→HDC hits={n_sim}, protect blocks delete, dialog 'No' keeps, delete OK"

        def values_tab() -> str:
            ov.hud.tabs.setCurrentWidget(ov.hud.values)
            sm.pump(min_sec=0.05)
            snap = engine.pomdp.values_snapshot()
            ov.hud.update_telemetry(ov._last_telemetry, "mock")
            txt = ov.hud.values.lbl_habits.text()
            assert "interrupt_cost" in txt and len(snap["A"]) > 0 and len(snap["C"]) == len(snap["C_init"])
            return f"A {len(snap['A'])}x{len(snap['A'][0])}, C {len(snap['C'])}, habits shown"

        def orb_anim() -> str:
            orb = ov.orb
            orb.set_speaking(True, 1.0)
            envs = []
            for _ in range(8):
                orb._animate()
                envs.append(orb._speak_env)
                time.sleep(0.02)
            grab_ok(orb)
            assert max(envs) > 0.2, envs
            orb.set_speaking(False)
            orb.set_sleeping(3.0)
            for _ in range(40):
                orb._animate()
            s_amt = orb.sleep_amount
            grab_ok(orb)
            orb.trigger_pulse()  # being addressed wakes it up
            for _ in range(40):
                orb._animate()
            assert s_amt > 0.85 and orb.sleep_amount < s_amt, (s_amt, orb.sleep_amount)
            return f"speak envelope max={max(envs):.2f}, sleep amount={s_amt:.2f} → woke to {orb.sleep_amount:.2f}"

        def nap() -> str:
            ov.run_nap_consolidation()
            sm.pump(min_sec=0.05)
            assert "昼寝固定化" in ov.bubble._text, ov.bubble._text
            for _ in range(30):
                ov.orb._animate()
            assert ov.orb.sleep_amount > 0.5
            return ov.bubble._text[:70]

        def exit_path() -> str:
            quit_called = []
            orig_quit = qt.quit
            qt.quit = lambda: quit_called.append(True)  # keep the process alive to report
            try:
                ov.sleep_and_exit()
            finally:
                qt.quit = orig_quit
            st = Path(cfg.runtime.state_path)
            assert quit_called and st.exists() and not ov.orb.isVisible() and not ov.hud.isVisible()
            info = MiniFluctlightEngine(cfg=cfg, device=prec.device, retina=engine.retina,
                                        text_encoder=engine.text_encoder, metrics_enabled=False
                                        ).load_checkpoint(st, apply_sleep_dt=False, archive_on_mismatch=False)
            assert info["loaded"], info
            return f"saved {st.stat().st_size / 1024:.0f} KB to temp, reloaded schema={info['schema_version']}, windows hidden"

        sm.check("real_capture_tick", real_capture_tick)
        sm.check("scan_reticle", scan_reticle)
        sm.check("autonomous_speech_guarded", speech_guarded)
        sm.check("chat_ask_screen", lambda: chat("いま画面で何を見てるの？", "ASK_SCREEN"))
        sm.check("chat_request_quiet", lambda: chat("ちょっと静かにしてて", "REQUEST_QUIET"))
        unity = _img((95, 45, 130), (60, 230, 190), (40, 250), layout=4)

        def concept_teaching() -> str:
            c0 = ov.guard_stats["checked"]
            # a screen seen once in passing is not asked about: pass by, look elsewhere, come back
            first = engine.tick(synthetic_image=unity, synthetic_context=_ctx("Unity.exe", "Scene", 8.0),
                                force_action="ASK_QUESTION", allow_nap=False)
            assert not first.ask_concept, first.concept_readiness
            for k in range(2):
                engine.tick(synthetic_image=imgs[k], synthetic_context=_ctx(idle=8.0), allow_nap=False)
            t = engine.tick(synthetic_image=unity, synthetic_context=_ctx("Unity.exe", "Scene", 8.0),
                            force_action="ASK_QUESTION", allow_nap=False)
            assert t.ask_concept and t.unknown_score >= 0.35, (t.ask_concept, t.unknown_score)
            ov._handle_telemetry(t)
            assert sm.pump(lambda: ov.guard_stats["checked"] > c0, timeout=20), "question never voiced"
            question = ov.bubble._text
            assert "教えて" in question and OFF_TOPIC not in question, question
            c1 = ov.guard_stats["checked"]
            ov.chat_panel.input_box.setText("これはUnityのシーン編集画面だよ")
            ov.chat_panel.btn_send.click()
            assert sm.pump(lambda: ov.guard_stats["checked"] > c1, timeout=20), "reply never arrived"
            reply = ov.bubble._text
            assert "Unityのシーン編集画面" in reply and len(engine.concepts) == 1, (reply, len(engine.concepts))
            for k in range(3):  # look elsewhere, then come back
                ov._handle_telemetry(engine.tick(synthetic_image=imgs[k % 2], synthetic_context=_ctx(idle=8.0), allow_nap=False))
            back = engine.tick(synthetic_image=unity, synthetic_context=_ctx("Unity.exe", "Scene", 8.0), allow_nap=False)
            ov._show_telemetry(back)
            ov.hud.tabs.setCurrentWidget(ov.hud.live)
            ov.hud.update_telemetry(back, "mock")
            assert back.concept_label == "Unityのシーン編集画面" and "既知" in ov.hud.live.lbl_concept.text()
            ov.hud.tabs.setCurrentWidget(ov.hud.explorer)
            sm.pump(min_sec=0.05)
            assert ov.hud.explorer.concept_table.rowCount() == 1
            grab_ok(ov.hud)
            return (f"first pass not asked (readiness {first.concept_readiness:.2f}), revisit asked "
                    f"({t.concept_readiness:.2f}); Q='{question[:26]}…' → taught → '{reply[:32]}…'; revisit sim={back.concept_sim:.3f} "
                    f"unknown {t.unknown_score:.2f}->{back.unknown_score:.2f}; memory tab lists 1 concept")

        def no_voice_bubble_pulse() -> str:
            menu = [a.text() for a in ov.tray_menu.actions()]
            assert not any(k in m for m in menu for k in ("TTS", "VOICEVOX", "声")), menu
            hud_buttons = [b.text() for b in ov.hud.findChildren(QPushButton)]
            assert not any("VOICEVOX" in b for b in hud_buttons), hud_buttons
            ov.bubble.show_message("テストの吹き出しだよ。", duration_sec=cfg.ui.bubble_duration_sec)
            ov._pulse_while_bubble("テストの吹き出しだよ。")
            sm.pump(min_sec=0.15)
            speaking = ov.orb._speak_until > time.monotonic()
            assert speaking and ov.bubble.isVisible(), (ov.orb._speak_until, ov.bubble.isVisible())
            return f"tray/HUD have no TTS items ({len(menu)} menu entries); orb pulses while the bubble is shown"

        def instance_lock() -> str:
            name = "Local\\MiniFluctlightDesktop_smoke"
            a = check_instance(acquire=True, scan_legacy=False, mutex_name=name)
            b = check_instance(acquire=True, scan_legacy=False, mutex_name=name)
            ok_b = b.ok
            a.release()
            c = check_instance(acquire=True, scan_legacy=False, mutex_name=name)
            ok_c = c.ok
            c.release()
            assert a.ok and not ok_b and b.mutex_held_elsewhere and ok_c, (a, b, c)
            return "first holder OK, second refused (ERROR_ALREADY_EXISTS), free again after release"

        sm.check("concept_teaching_chat", concept_teaching)
        sm.check("no_voice_bubble_pulse", no_voice_bubble_pulse)
        sm.check("single_instance_lock", instance_lock)
        sm.check("values_tab", values_tab)
        sm.check("memory_explorer", explorer)
        sm.check("orb_speak_sleep_anim", orb_anim)
        sm.check("nap_consolidation", nap)
        sm.check("sleep_and_exit", exit_path)
    else:
        engine.release_gpu_memory()
        for w in (ov.reticle, ov.bubble, ov.chat_panel, ov.hud, ov.orb):
            w.hide()
        ov.tray.hide()
        chat_ms = []

    peak = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0.0
    reserved = torch.cuda.max_memory_reserved() / 2**20 if torch.cuda.is_available() else 0.0
    ok = all(r[0] for r in sm.results)
    for passed, name, msg in sm.results:
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {msg}")
    warm = lat_brain[1:] if len(lat_brain) > 1 else lat_brain
    print(
        f"[Summary] {sum(r[0] for r in sm.results)}/{len(sm.results)} PASS | brain tick first={lat_brain[0]:.1f} ms, "
        f"warm mean={sum(warm) / len(warm):.1f} ms (max {max(warm):.1f}) | UI handle+paint mean="
        f"{sum(lat_ui) / len(lat_ui):.1f} ms"
        + (f" | chat round-trip mean={sum(chat_ms) / len(chat_ms):.0f} ms (mock VLM)" if chat_ms else "")
        + f" | guard checked={ov.guard_stats['checked']} replaced={ov.guard_stats['rejected']}"
        f" | peak VRAM allocated={peak:.1f} MB (reserved {reserved:.1f} MB)"
    )
    ov._executor.shutdown(wait=True)
    del engine, ov
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"[Cleanup] temp dir removed={not tmp.exists()}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
