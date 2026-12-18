# magnetic_field_PM

Panel method for the computation of magnetic fields of arbitrary magnet geometries.

## Current capabilities

- Compute magnetic fields analytically for finite straight wires and closed wire loops.
- Model uniform-current conductor segments with planar quadrilateral cross sections and
  compute their magnetic fields from analytic surface integrals.
- Assemble and visualize conductor segments and centerline wire loops, with configurable
  colors and optional panel-edge, normal, and current-density overlays.
- View VTK scenes interactively; closing a window in a notebook displays its last view as
  a static image in the cell output.
- Load STL geometry into VTK (`SurfaceModel`), triangulate and clean surface meshes,
  check topology and mesh quality, and create volume meshes (`VolumeModel`).
- Detect feature edges on surface models.

## Requirements

- Python 3.10+
- NumPy, SciPy, and VTK
- For the demo notebook: Jupyter and Matplotlib

### virtual environment setup

- python3.12 -m venv venv-occ
- source venv-occ/bin/activate
- python -m pip install --upgrade pip
- python -m pip install cadquery-ocp jupyterlab ipykernel \
  (this also installs numpy matplotlib vtk)
- python -m pip install scipy
- python -m ipykernel install --user \
  --name occ-pip \
  --display-name "Python 3.12 (OpenCascade)"

## Run

### Geometry preparation

From the project folder:
```bash
python3 geometry_preparation.py
```

The script reads `test_part.stl`, cleans and checks the surface mesh, creates a volume mesh, and opens an interactive VTK wireframe view.

If cleanup cannot produce a Gmsh-ready model, execution stops with a diagnostic reason.

### Race-track coil demo

Open [`demo/RaceTrackCoil.ipynb`](demo/RaceTrackCoil.ipynb) in Jupyter or VS Code and run
its cells in order. It demonstrates building a coil from conductor segments, creating a
centerline wire loop, evaluating fields, and visualizing the geometry.
