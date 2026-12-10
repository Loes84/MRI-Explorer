@echo off
rem MRI-Explorer menu for the 3D Slicer scenes (local only). Requires SLICER_EXE.
:menu
cls
echo MRI-Explorer: 3D Slicer scenes
echo.
echo  1  Skull base / cranial nerve exploration scene  (phase 2)
echo  2  Point-of-interest review scene                (phase 2)
echo  3  Orbit segmentation scene                      (phase 3)
echo  4  Brain atlas                                   (phase 4)
echo  0  Exit
echo.
set /p c=Choice: 
if "%c%"=="1" call "%~dp0open_slicer_scene.bat" phase2_slicer_scene
if "%c%"=="2" call "%~dp0open_slicer_scene.bat" phase2_poi_review
if "%c%"=="3" call "%~dp0open_slicer_scene.bat" phase3_slicer_scene
if "%c%"=="4" call "%~dp0open_slicer_scene.bat" phase4_slicer_atlas
if "%c%"=="0" exit /b
pause
goto menu
