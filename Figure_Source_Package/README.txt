Figure Source Data, Plotting Scripts, and Original Figures
==========================================================

Manuscript:
  Indirect measurement of 4D ocean sound speed fields with calibrated uncertainty

Overview
--------
This package provides the source numerical data, standalone Python plotting
scripts, individual subfigures generated directly by Python (Matplotlib), and
final composite figures included in the manuscript (Figs. 1-9).

Directory Structure
-------------------
- Fig1/
    fig1_framework.png          Final composite architecture figure (300 DPI)
    fig1_framework.svg          Vector assembly file (Inkscape SVG) combining
                                the Python-generated data subfigures with
                                schematic blocks, arrows, and labels
    subfigures/
      input_depth_slices/       Input reanalysis anomaly slices (z = 0, 125, 800 m)
      conformal_distribution/   Conformal nonconformity score density & threshold k
      output_depth_slices/      Reconstructed sound speed slices (z = 0, 125, 800 m)
      output_sound_speed_profile/  Vertical residual profile with uncertainty bands

- Fig2/ through Fig9/
    fig{N}_*.png                Final multi-panel figure matching the manuscript
    subfigures/<panel>/         One subfolder per subfigure panel containing:
                                  - Source data file(s) (.csv / .npz / .json)
                                  - Standalone Python script (plot_*.py)
                                  - Subfigure PNG generated directly by the script

Workflow
--------
1. Each data panel is generated independently in Python (Matplotlib) directly
   from the corresponding experimental output stored in its subfigures/<panel>/
   folder.
2. Multi-panel manuscript figures (Figs. 2-9) and the framework diagram (Fig. 1)
   are assembled manually from the Python-generated subfigures in a vector
   graphics editor (Inkscape) to arrange panel layouts and add panel labels,
   annotations, or schematic flow elements before exporting the final 300-DPI
   PNG figures.

Reproducing Subfigures
----------------------
Requirements: Python 3.9+ with numpy, matplotlib, and scipy.

To regenerate any individual subfigure, run its script from its own folder:

    cd Fig3/subfigures/panel_a_uncertainty_budget
    python plot_panel_a_uncertainty_budget.py

Each script loads only the local data file(s) in its folder and outputs the
corresponding 300-DPI PNG in the same directory.
