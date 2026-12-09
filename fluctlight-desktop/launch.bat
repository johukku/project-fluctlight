@echo off
cd /d %~dp0
uv run python scripts/run_agent.py %*
