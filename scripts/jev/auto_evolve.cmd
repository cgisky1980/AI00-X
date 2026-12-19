@echo off
setlocal
rem Automated CUA JEV head evolution: accumulate verified telemetry, retrain when enough new
rem samples arrive, and install a new production release only when all calibration gates pass.
rem When AI00_EVOLVE_BASE_URL/API_KEY/MODEL are set, the retrain also asks the remote teacher
rem for extra cross-app labeled examples (--remote-generate); otherwise it skips cleanly.
cd /d "%~dp0..\.."
set JEV_BACKBONE=01b
if not exist ".ai00-x-dev\models\jev\candidates\cua-evolve" mkdir ".ai00-x-dev\models\jev\candidates\cua-evolve"
uv run --with torch --with numpy --with pyarrow scripts/jev/evolve_cua_heads.py --auto --install --min-new 8 --remote-generate 24 >> ".ai00-x-dev\models\jev\candidates\cua-evolve\evolve.log" 2>&1
