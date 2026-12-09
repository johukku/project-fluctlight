"""Startup diagnostics for the language cortex / GPU / disk, with the shortest fix commands.

Verified install path (2026-12): `winget install --id Ollama.Ollama -e`, then
`ollama pull qwen3-vl:4b-instruct` (tag listed on ollama.com/library/qwen3-vl, about 3.3 GB).
Read-only: nothing is installed or downloaded from here.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import requests

from fluctlight_desktop.config import FluctlightConfig


@dataclass
class DiagItem:
    name: str
    status: str  # ok | warn | missing | info
    detail: str
    hint: str = ""

    def line(self) -> str:
        mark = {"ok": "OK ", "warn": "!! ", "missing": "-- ", "info": "   "}.get(self.status, "   ")
        tail = f"\n      -> {self.hint}" if self.hint else ""
        return f"[{mark}] {self.name}: {self.detail}{tail}"


def _find_ollama_cli() -> str | None:
    found = shutil.which("ollama")
    if found:
        return found
    cand = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
    return str(cand) if cand.exists() else None


def _get_json(url: str, timeout: float = 0.8) -> object | None:
    try:
        r = requests.get(url, timeout=timeout)
        if r.status_code == 200:
            return r.json()
    except Exception:
        return None
    return None


def _user_env(name: str) -> str | None:
    """Persistent user environment variable (HKCU\\Environment), read-only; falls back to this process."""
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            return str(winreg.QueryValueEx(key, name)[0])
    except (ImportError, OSError):
        return os.environ.get(name)


def run_diagnostics(cfg: FluctlightConfig, check_gpu: bool = True) -> list[DiagItem]:
    items: list[DiagItem] = []
    vc = cfg.voice
    model = vc.model

    # --- Language cortex (local VLM) ---------------------------------------------------------
    cli = _find_ollama_cli()
    tags = _get_json(f"{vc.ollama_url.rstrip('/')}/api/tags")
    models = [m.get("name", "") for m in (tags or {}).get("models", [])] if isinstance(tags, dict) else []
    if cli is None and tags is None:
        items.append(DiagItem(
            "Ollama", "missing", "未インストール（言語皮質は Proto-Translator で動作中）",
            f"winget install --id Ollama.Ollama -e  →  ollama pull {model}  （約3.3GB・VRAM 約4GB）",
        ))
    elif tags is None:
        items.append(DiagItem("Ollama", "warn", f"CLI あり（{cli}）だがサーバー未起動",
                              "スタートメニューから Ollama を起動するか `ollama serve`"))
    else:
        items.append(DiagItem("Ollama", "ok", f"サーバー応答あり（モデル {len(models)} 件）"))
        cache = _user_env("LLAMA_ARG_CACHE_RAM")
        if cache is None:
            items.append(DiagItem(
                "Ollama RAM", "warn",
                "プロンプトキャッシュが既定（最大 8GB）のまま。使ううちに RAM が数 GB 増えます（アプリが 2GB 超で自動的に降ろします）",
                "ユーザー環境変数 LLAMA_ARG_CACHE_RAM=0 を設定して Ollama を再起動（README 参照）",
            ))
        else:
            items.append(DiagItem("Ollama RAM", "ok", f"LLAMA_ARG_CACHE_RAM={cache}"))
        if model in models:
            items.append(DiagItem("VLMモデル", "ok", model))
        else:
            vl = [m for m in models if "vl" in m.lower() or "vision" in m.lower()]
            items.append(DiagItem(
                "VLMモデル", "warn",
                f"{model} 未取得" + (f"（代わりに {vl[0]} を使用）" if vl else ""),
                f"ollama pull {model}  →  ollama list で確認",
            ))
    oa = _get_json(f"{vc.openai_url.rstrip('/')}/models")
    if oa is not None:
        items.append(DiagItem("OpenAI互換サーバー", "ok", vc.openai_url))

    # --- GPU / disk -----------------------------------------------------------------------------
    if check_gpu:
        try:
            import torch

            if torch.cuda.is_available():
                free_b, total_b = torch.cuda.mem_get_info()
                free_mb, total_mb = free_b / 2**20, total_b / 2**20
                status = "ok" if free_mb >= 4800 else "warn"
                hint = "" if status == "ok" else "VLM（約4GB）と同時に使うには他の GPU アプリを閉じてください"
                items.append(DiagItem("GPU", status, f"{torch.cuda.get_device_name(0)} 空き {free_mb:.0f}/{total_mb:.0f} MB", hint))
            else:
                items.append(DiagItem("GPU", "warn", "CUDA 不可（CPU 動作）"))
        except Exception as exc:  # pragma: no cover
            items.append(DiagItem("GPU", "warn", f"確認失敗: {exc}"))
    state_dir = cfg.resolve_state_path().parent
    probe = state_dir if state_dir.exists() else cfg.project_root
    free_gb = shutil.disk_usage(probe).free / 2**30
    items.append(DiagItem("ディスク", "ok" if free_gb >= 20 else "warn", f"{probe.anchor} 空き {free_gb:.1f} GB",
                          "" if free_gb >= 20 else "20GB 以上の空きを確保してください"))
    return items


def format_report(items: list[DiagItem]) -> str:
    return "\n".join(i.line() for i in items)


def chat_summary(items: list[DiagItem]) -> str:
    """One short line per actionable item for the chat panel."""
    lines = []
    for i in items:
        if i.status in ("missing", "warn"):
            lines.append(f"・{i.name}: {i.detail}" + (f"\n　→ {i.hint}" if i.hint else ""))
    return "起動時診断\n" + "\n".join(lines) if lines else "起動時診断: すべて OK"
