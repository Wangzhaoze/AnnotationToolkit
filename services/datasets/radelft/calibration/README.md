# RaDelft scene calibration

`Scene6/calibration.json` is an unchanged copy of ADDataViewer's accepted
`radelft_scene6_multisensor_v4/calibration.json` (2026-10-22).
SHA256: `ebb3a5f1d20fd79d229f179ad59cf0cbe0ba38b223c74023d86deb954cf303dd`.
The corresponding `cache/motion_samples.npz` is also unchanged and verified against
the checksum in the calibration document.

Use the supplied rectified JPEG with its rectified K/P and zero D. All static
corrections are already compiled into the matrix; there are no additional Euler
adjustments in the adapter.

The adapter deskews each organized scan to its LiDAR header, preserving the raw
firing row before dropping NaN XYZ, and normalizes the known short scan by its
actual row count. Inference and the web point layer use the same corrected XYZ.
The frame endpoint supplies an effective camera transform at the matched image
time. This dynamic pose is distinct from the unchanged static calibration matrix.

Radar parameters retain their provisional status. The full body/LiDAR SE3 remains
unknown; GPS/IMU poses are not relabeled as calibrated LiDAR world poses.

Only Scene6 is covered. A future scene can supply its own matching calibration
under this directory. The adapter will not silently reuse Scene6 calibration on
other scenes or reconstruct the old visualizer's hand-tuned rotations.
