# FP-CVO

Finite-Patch CVO estimates the rigid transform between two point clouds.
It models each observation as a local surface patch and aggregates
neighborhood-constrained kernel responses in both registration directions.

| Mode | Resolution schedule | Use |
| --- | --- | --- |
| `single` | One voxel resolution throughout. Two pose stages use the same geometry and different kernel settings. | Default for pair registration. |
| `multi` | The original coarse, medium, and fine sequence, with pose transfer between levels. | Run the earlier multiresolution implementation. |

Both modes use the registration kernels and parameters from the corresponding
frozen builds. Geometry preprocessing and pose updates run on the CPU.
Candidate search and objective evaluation use CUDA.

To reproduce a paper benchmark, select its archived build and runtime preset
from the [paper benchmark instructions](provenance/paper-benchmarks.md).

## Build

Use Linux with a C++17 compiler, CMake 3.24 or later, OpenMP, CUDA 12,
Eigen, PCL, and small_gicp 1.0.1. The CUDA architecture defaults to
89, which targets Ada GPUs. To use a different compatible GPU, set
`CMAKE_CUDA_ARCHITECTURES` when configuring the build.

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build --parallel 4

For dependencies installed in separate prefixes, pass those prefixes via
`CMAKE_PREFIX_PATH`. Point `CUDAToolkit_ROOT` and `CMAKE_CUDA_COMPILER` at the
intended CUDA installation if more than one version is available. Set
`FPCVO_BUILD_PCD=OFF` to omit the PCD executables.
The C++ compiler and runtime must match the PCL installation. If PCL comes
from a separate environment, use its toolchain or put that environment's
library directory on the link and runtime library search paths.

## Register a pair

The tool accepts two KITTI BIN files (little-endian float32 X, Y, Z,
intensity) or two PCD files containing XYZ points in meters.

    python3 tools/register_pair.py --mode single --preset kitti \
      --fixed reference.bin --moving current.bin

    python3 tools/register_pair.py --mode multi \
      --fixed reference.bin --moving current.bin

For the single-resolution PCD adapter, select the dataset setup with
`--preset eth3d`, `--preset nuscenes`, or `--preset waymo`. Presets are in
[`configs/single_resolution.json`](configs/single_resolution.json). The voxel
and support values in that file are the native multipliers. Appendix B of
the manuscript gives the corresponding multiples of the input scale.

Both commands initialize from identity and print a 4 by 4 matrix that
transforms **moving** coordinates into the **fixed** frame. Use
`--initial initial.txt` to supply the first three rows of an initial transform.
Use `--raw` to inspect native convergence and evaluation diagnostics.
The resident executables are in `build/bin/` and accept repeated requests
over standard input. The message format is documented at the top of
[`multiresolution_fpn_csk_resident.cpp`](src/common/engine/multiresolution_fpn_csk_resident.cpp).

The original multiresolution build rejects inputs whose compact-cloud
capture branch requests more candidates than its CUDA kernel supports.
Use single mode for those inputs.

## Source layout

- `src/common/` contains the identical source dependencies used by both modes.
- `src/single/` and `src/multi/` contain each mode's host schedule and CUDA implementation.
- `cmake/FrozenFlags.cmake` records the registration compile definitions from each frozen build.
- `provenance/frozen-builds.json` records the original binary and exported source hashes.
- `src/paper/` and `configs/paper_benchmarks.json` contain the benchmark runners and settings.

See [integration verification](provenance/verification.md) for the build
and frozen-binary comparisons.
