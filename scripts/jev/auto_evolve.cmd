@echo off
setlocal
rem Automated CUA JEV head evolution: accumulate verified telemetry, retrain when enough new
rem samples arrive, and install a new production release only when all calibration gates pass.
cd /d "%~dp0..\.."
set JEV_BACKBONE=01b
if not exist ".ai00-x-dev\models\jev\candidates\cua-evolve" mkdir ".ai00-x-dev\models\jev\candidates\cua-evolve"
uv run --with torch --with numpy --with pyarrow scripts/jev/evolve_cua_heads.py --auto --install --min-new 8 >> ".ai00-x-dev\models\jev\candidates\cua-evolve\evolve.log" 2>&1
