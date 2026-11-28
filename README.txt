Supplementary materials
A Controlled Benchmark for Temporal Reprojection Success and Accuracy in Real-Time Rendering

Open HPC-UA-2026-benchmark-supplement.docx for the experimental protocol. The figures folder contains the nine illustrations embedded in the submission manuscript. Extract this ZIP before running scripts. Run the commands below from the extracted root.

Guide to the evidence
Fig. 1   research/gmAofKkLc6.mp4, the motivating camera-orbit recording (frames at 8 and 16 seconds).
Fig. 2   Stationary cube, star and U-channel. See stationary-relative.csv.
Fig. 3   Distance and lighting errors. See cube-angle-sweep.csv.
Fig. 4   Moving-view diagnostics. See object-relative-projection.csv.
Fig. 5   Primary view and cubemap at two resolutions. See coverage-angle-sweep.csv.
Figs. 6–7   Star and U-channel masks. See the geometric reference in research/reprojection_benchmark.py.
Fig. 8   Depth separation. See separation-sweep.csv.
Fig. 9   Fixed and moving jitter histories. See jitter-angle-sweep.csv.

Measurement CSVs, control results and GPU shaders are under research/reprojection-adjustments. The results folder holds the CPU orbit and motion control JSONs. Supporting runs include method variants beyond the five compared in Fig. 3. Each GPU harness includes the three WGSL functions it uses from the renderer in renderer-functions.wgsl. The protocol links to the renderer revision used for the recording.

Redraw the charts from the supplied measurements
Use Python 3 with NumPy, Matplotlib and Pillow. The plotting scripts were checked with Matplotlib 3.11.2.
  python research/plot_figure_3.py
  python research/plot_chart_sweep.py
The first command writes regenerated/Fig-3.png. The second produces chart-coverage.png, chart-separation.png and chart-jitter.png in research/reprojection-adjustments, as well as earlier diagnostic plots. The submitted artwork is in figures.

Repeat the measurements
In an x64 Visual Studio developer shell with C++17 and OpenMP, compile the CPU reference and write fresh results to a separate folder.
  mkdir replay
  cl /nologo /O2 /EHsc /openmp /std:c++17 /LD research/spatial_history.cpp /link /OUT:spatial_history.dll
  python research/spatial_orbit.py spatial_history.dll replay
  python research/chart_sweep.py spatial_history.dll replay

For the GPU comparison on Windows, extract research/reprojection-adjustments/bilinear-identity-harness.zip into a folder named harness. The bundled launcher expects a WebGPU-capable Chrome installation and specifies its executable path in harness/run.py. Adjust that path if necessary. Run from the extracted archive root.
  python harness/assemble.py
  python harness/prepare.py
  python research/reprojection-adjustments/cube_cubemap_precision.py harness replay/cubemap replay/cube-angle-sweep.csv
For moving object diagnostics, prepare the other two model buffers with geometry/cube/prepare.py and geometry/U-channel/prepare.py. Pass harness, geometry/cube, geometry/U-channel, a fresh scratch folder and an output CSV to object_projection.py, in that order. For stationary diagnostics, translation_projection.py accepts the harness, scratch directory, output directory and --stationary. The corresponding plot scripts are plot_object_projection.py and plot_translation.py. The GPU runners generate large intermediate buffers; the measured CSV files can be inspected independently.

SHA256SUMS.txt lists SHA-256 checksums for all payload files.
