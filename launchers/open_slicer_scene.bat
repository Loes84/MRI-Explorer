@echo off
rem Open an MRI-Explorer 3D Slicer scene (display only; nothing is saved).
rem Usage: open_slicer_scene.bat ^<script name without .py^>
rem   e.g. open_slicer_scene.bat phase4_slicer_atlas
rem Requires the environment variable SLICER_EXE (full path to Slicer.exe).
setlocal
if "%~1"=="" (
  echo Usage: %~nx0 phase2_slicer_scene ^| phase2_poi_review ^| phase3_slicer_scene ^| phase4_slicer_atlas
  exit /b 1
)
if not defined SLICER_EXE (
  echo Set SLICER_EXE to the full path of Slicer.exe, e.g.  set SLICER_EXE=C:\path\to\Slicer.exe
  exit /b 1
)
rem Data location: keep MRI_EXPLORER_ROOT if already set, otherwise use the repository root.
if not defined MRI_EXPLORER_ROOT set "MRI_EXPLORER_ROOT=%~dp0.."
set "SCRIPT=%~dp0..\Scripts\%~1.py"
if not exist "%SCRIPT%" (
  echo Script not found: %SCRIPT%
  exit /b 1
)
start "" "%SLICER_EXE%" --python-script "%SCRIPT%"
endlocal
