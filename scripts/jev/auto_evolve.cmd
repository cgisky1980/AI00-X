@echo off
setlocal
rem Automated CUA JEV head evolution: accumulate verified telemetry, retrain when enough new
rem samples arrive, and install a new production release only when absolute gates pass and
rem the candidate wins on the chronological real-user holdout (with real routing negatives
rem logged by the island); preset synthetic calibration only logs non-blocking warnings.
rem When the desktop app is running, the retrain also asks the local AI gateway (configured
rem remote teacher) for extra cross-app labeled examples; explicit AI00_EVOLVE_BASE_URL/API_KEY/
rem MODEL overrides it, and any network failure skips cleanly without blocking local training.
cd /d "%~dp0..\.."
set JEV_BACKBONE=01b
if not exist ".ai00-x-dev\models\jev\candidates\cua-evolve" mkdir ".ai00-x-dev\models\jev\candidates\cua-evolve"
uv run --with torch --with numpy --with pyarrow scripts/jev/evolve_cua_heads.py --auto --install --min-new 8 --remote-generate 24 >> ".ai00-x-dev\models\jev\candidates\cua-evolve\evolve.log" 2>&1
