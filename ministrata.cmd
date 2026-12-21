@echo off
rem ministrata - launch one of the ministrata-1034 models (OpenAI-compatible server, RX 6400 / gfx1034 tuned).
rem The cmd.exe wrapper for ministrata.ps1 (double-click, PATH, or from any shell):
rem   ministrata.cmd                  pick a model from a menu
rem   ministrata.cmd mellum-think    launch it (ministrata.cmd --list for the names)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0ministrata.ps1" %*
exit /b %errorlevel%