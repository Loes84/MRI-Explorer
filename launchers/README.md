# Launchers (Windows)

| File | Purpose |
|---|---|
| `open_slicer_scene.bat <script>` | Starts 3D Slicer with one of the scene scripts in `Scripts/` (`phase2_slicer_scene`, `phase2_poi_review`, `phase3_slicer_scene`, `phase4_slicer_atlas`) |
| `mri_explorer_menu.bat` | Small menu for the four scenes |

Set `SLICER_EXE` once, for example `setx SLICER_EXE "C:\path\to\Slicer.exe"`, and open a new terminal. If `MRI_EXPLORER_ROOT` is not set, the launcher sets it to the repository folder, so the scenes find `config/`, `NIfTI/` and `results/` there. Set it yourself if the data live elsewhere.

The scenes need the corresponding phase outputs in `results/` and your `config/phase*.json`. They load data for display only and save nothing. Optional unattended screenshots: set `P2_SCREENS=1`, `P3_SCREENS=1` or `P4_SCREENS=1` (and `P*_EXIT=1` to close Slicer afterwards).

On Linux/macOS: `MRI_EXPLORER_ROOT=$PWD Slicer --python-script Scripts/phase4_slicer_atlas.py`.
