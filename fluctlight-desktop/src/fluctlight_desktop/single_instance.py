"""Single-instance guard for the resident agent.

Two layers:
  1. A Windows named mutex `Local\\MiniFluctlightDesktop` held for the lifetime of a resident agent (GUI or
     headless). A second resident agent sees ERROR_ALREADY_EXISTS and must not start (two brains would race on
     state/ and the GPU).
  2. A one-off scan for older agents (v2.x) that predate the mutex: python processes whose command line runs
     `run_agent.py` without --dry-run / --diagnose.
`--dry-run` and `--diagnose` never take the lock; they only warn, since they write nothing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from fluctlight_desktop import winproc

MUTEX_NAME = "Local\\MiniFluctlightDesktop"
_READ_ONLY_FLAGS = ("--dry-run", "--diagnose")


@dataclass
class InstanceStatus:
    ok: bool
    mutex_held_elsewhere: bool = False
    legacy_pids: list[int] = field(default_factory=list)
    lock: winproc.NamedMutex | None = None

    def message_ja(self) -> str:
        parts = []
        if self.mutex_held_elsewhere:
            parts.append("Mini-Fluctlight はすでに常駐しています（二重起動防止ロック）。")
        if self.legacy_pids:
            parts.append(f"旧バージョンのエージェントが動いています（PID {', '.join(map(str, self.legacy_pids))}）。")
        if not parts:
            return "常駐エージェントは他にありません。"
        return " ".join(parts) + " 先に既存のほうを右クリック→『おやすみ』で終了してから起動してください。"

    def release(self) -> None:
        if self.lock is not None:
            self.lock.release()
            self.lock = None


def find_legacy_agents(exclude: list[int] | None = None) -> list[int]:
    skip = set(exclude or []) | {winproc.current_pid()} | set(winproc.ancestors(winproc.current_pid()))
    out = []
    for pid, cmd in winproc.python_command_lines():
        low = cmd.lower()
        if pid in skip or "run_agent.py" not in low or any(f in low for f in _READ_ONLY_FLAGS):
            continue
        out.append(pid)
    return out


def check_instance(acquire: bool, scan_legacy: bool = True, mutex_name: str = MUTEX_NAME) -> InstanceStatus:
    """acquire=True for resident modes (keeps the mutex in the returned status); False only inspects."""
    lock = winproc.NamedMutex(mutex_name)
    held_elsewhere = not lock.acquired
    if not acquire or held_elsewhere:
        lock.release()
        lock = None
    legacy = find_legacy_agents() if scan_legacy else []
    ok = not held_elsewhere and not legacy
    if not ok and lock is not None:
        lock.release()
        lock = None
    return InstanceStatus(ok=ok, mutex_held_elsewhere=held_elsewhere, legacy_pids=legacy, lock=lock)
