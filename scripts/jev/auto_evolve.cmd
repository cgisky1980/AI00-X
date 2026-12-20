@echo off
setlocal
rem Automated CUA JEV head evolution (Rust trainer; no Python/uv runtime).
rem Accumulates verified telemetry samples, retrains the three CUA heads in Rust when enough new
rem samples arrive, evaluates on a chronological real-user holdout with real routing negatives,
rem and installs a new jev-zh-01b-rN release only when gates and baseline comparison pass.
rem The Rust trainer calls the existing Rust feature extractor (extract_router_features.exe) for
rem new texts and asks the locally running desktop gateway for optional synthetic teacher samples
rem (AI00_EVOLVE_BASE_URL/API_KEY/MODEL overrides it; failures skip cleanly).
cd /d "%~dp0..\.."
if not exist ".ai00-x-dev\models\jev\candidates\cua-evolve" mkdir ".ai00-x-dev\models\jev\candidates\cua-evolve"
if not exist "target\release\jev-cua-evolve.exe" (
  echo [auto_evolve] missing target\release\jev-cua-evolve.exe: run "cargo build --release -p jev-evolve" first
  exit /b 1
)
"target\release\jev-cua-evolve.exe" --auto --install --min-new 8 --remote-generate 24 >> ".ai00-x-dev\models\jev\candidates\cua-evolve\evolve.log" 2>&1
