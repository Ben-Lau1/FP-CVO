# FP-CVO paper benchmarks

Each dataset selects the archived build that produced its FP-CVO result in
the paper. All five releases share the source tree. Select the matching
dataset in CMake and the registration command.

| Dataset | Release tag | Archived implementation | Input |
| --- | --- | --- | --- |
| KITTI | `paper-kitti-v1` | Fixed resolution, with the stage temperature and stopping scale from the complete sequence run | KITTI XYZI `.bin` |
| ETH3D | `paper-eth3d-v1` | Fixed resolution with the strict stopping configuration | XYZ `.pcd` |
| nuScenes | `paper-nuscenes-v1` | Multiresolution schedule with a coarse bandwidth factor of 3.0 | XYZ `.pcd` |
| Waymo | `paper-waymo-v1` | Adaptive tangential geometry, native candidate search, and scalar leverage | XYZ `.pcd` |
| ModelNet40 | `paper-modelnet40-v1` | The same build as Waymo, using its extent-based object path | XYZ `.pcd` |

## Build and run

Use the [project build requirements](../README.md#build). For example, to run
the KITTI version from its release checkout, use

```sh
cmake -S . -B build-kitti -DCMAKE_BUILD_TYPE=Release -DFPCVO_PAPER_DATASET=kitti
cmake --build build-kitti --parallel 4
python3 tools/register_pair.py --paper-dataset kitti --build-dir build-kitti \
  --fixed scan_000000.bin --moving scan_000001.bin
```

For each of the other releases, use its lowercase dataset name in both
commands and supply its prepared XYZ PCD files. Set
`FPCVO_PAPER_DATASET=all` to build the four distinct runners at once. The
[preset file](../configs/paper_benchmarks.json) sets the archived runtime
values and thread counts. Use the listed input format and the benchmark's
prepared point clouds. The pair runner initializes at identity and prints
the transform from the moving cloud to the fixed cloud.

## Verified results

The complete archived relative poses were re-scored with the original
benchmark ground truth and aggregation. Fresh solves from the rebuilt
sources used hash-checked archived point clouds and were compared with the
original binaries and the stored estimates. The
[verification record](paper-verification.json) records the coverage of each
check and the unrounded aggregate values.

| Dataset | Coverage | Paper result |
| --- | --- | --- |
| KITTI | 23,190 pairs, 11 sequences | 0.9784% translation and 0.003623 deg/m rotation |
| ETH3D | 2,798 pairs, 5 sequences, 2,416 ground-truth-eligible pairs | 0.005566 RPE and 0.066726 APE |
| nuScenes | 5,869 pairs, 150 scenes | 1.2630 m and 0.9120 deg trajectory RMSE, 98.14% pair success |
| Waymo | 39,785 pairs, 202 contexts | 1.3380 m and 0.5780 deg trajectory RMSE, 99.96% pair success |
| ModelNet40 | 9,872 pairs, 2,468 per condition | 85.20% noise, 70.90% outliers, 4.10% slab crop, and 84.00% random crop success |

KITTI uses odometry segment errors averaged equally across sequences.
ETH3D averages the full-pose trajectory scores over the five sequences.
nuScenes and Waymo compose poses from the first frame and pool trajectory
errors over the benchmark cohort. The 184 Waymo contexts completed by all
methods give 1.2100 m and 0.5940 deg trajectory RMSE. A nuScenes or Waymo
pair succeeds if its translation and rotation errors are below 0.2 m and
1 degree. ModelNet40 counts all 2,468 pairs per condition with success
thresholds of 0.1 translation units and 5 degrees. The displayed values
follow the paper's rounding. ModelNet40's success rates use one decimal
place followed by a trailing zero.

The [source manifest](paper-builds.json) records archive executable hashes
and normalized source hashes. KITTI and ETH3D also use the previously
exported `multi` CUDA backend in the [frozen build manifest](frozen-builds.json).
The build configuration preserves the recorded solver variants and settings.
Use the prepared point clouds and original ground truth for a full benchmark
run. The archive re-scoring also uses the original saved pairwise estimates.
