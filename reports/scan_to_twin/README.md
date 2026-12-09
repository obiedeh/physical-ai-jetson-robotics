# Scan to twin and CAD/BIM to twin, checked in Isaac Sim

Two ways into a simulation-ready OpenUSD twin, each checked against an independent source inside Isaac Sim 6.2:

- **Scan path:** a depth scan from the rover becomes a twin; checked against the real depth image and by dropping objects on it.
- **CAD/BIM path:** an IFC building model is converted with the HOOPS converter in Isaac Sim, made simulation-ready in an overlay layer, and checked against a second geometry kernel (IfcOpenShell) element by element, beam by beam with a simulated LiDAR, and by dropping objects on its floors. [Jump to it](#cadbim-path-an-ifc-building-model-to-a-simulation-ready-twin).

## Scan path: a depth scan from the rover becomes an OpenUSD twin

**Status: measured, single static view, simulation checks only.** One RGB-D capture from the ROSMASTER M3 Pro's depth camera on the jetson-orin-nx became a gravity-aligned OpenUSD twin in metres with a collider and a matched camera. Inside Isaac Sim 6.2 on the rtx-5090-workstation the twin re-renders the real depth image to a 0.69 mm mean absolute error (95th percentile 4.1 mm, 95.3 percent of pixels within 5 mm), and 10 of 10 cubes dropped on the scanned floor and desk top come to rest on the scanned surface. The twin also measures the desk at 0.778 m above the floor and level with it to 2.4 degrees; no tape measurement exists yet to check that number.

What this does not establish: real-world accuracy of the scan (the depth check closes the chain on the same data the twin was built from), the LiDAR cross-check (the camera and LiDAR saw no common surface in this capture, below), multi-view coverage, a Gaussian-splat twin, or SimReady conformance (neither twin has been through NVIDIA's asset or SimReady validators). Raw captures and renders stay on `/mnt/backup/scan_to_twin` and are not published: the capture shows a private room and a person.

## What ran, and where

| Stage | Board | Software |
|---|---|---|
| Capture | jetson-orin-nx (ROSMASTER M3 Pro) | ROS 2 Humble; vendor `orbbec_camera` driver, `dabai_dcw2.launch.py depth_registration:=true`; micro-ROS agent for the LiDARs and IMU |
| Build | rtx-5090-workstation | Python, `usd-core`, numpy, scipy |
| Checks | rtx-5090-workstation, RTX 5090, driver 580.196.07 | Isaac Sim 6.2 (Kit 110.4.0), PhysX, Replicator `distance_to_image_plane` |

Sensors: Orbbec DaBai DCW2 (640 x 480 colour at 29.6 Hz, depth aligned to colour at 10.0 Hz, measured on the board); two ToF LiDARs, `/scan0` and `/scan1`, 270 degrees, 500 beams, 7.1 Hz. The rover was not moved and no motion command was sent.

## Pipeline

1. **Capture** (`isaac/scan_to_twin/capture/run_capture.sh`, `capture_static_rgbd.py`): starts the drivers, records 60 depth frames, 30 colour frames, 40 sweeps per LiDAR, 200 IMU samples and the static TF, stops the drivers. 8.1 s of recording; 18.9 MB record (`capture.npz` sha256 `069d1161…62f9`).
2. **Build** (`isaac/scan_to_twin/build_scan_twin.py`):
   - per-pixel median of the 60 depth frames; a pixel is kept when valid in 80 percent of frames with spread under max(10 mm, 1 percent). Kept 263,862 of 307,200 pixels (85.9 percent); 2,359 rejected as moving (a person's arm was in view); kept-pixel noise 1.19 mm median, 6.58 mm at the 95th percentile;
   - back-projection with the colour intrinsics (fx 479.57, fy 479.53, cx 319.01, cy 243.39; distortion under 0.02 ignored);
   - gravity from the scene: sequential RANSAC found the floor (1.136 m below the camera) and the desk top (0.358 m below, 2.4 degrees from parallel), so the floor fixes "up" and z = 0. The IMU confirms the base was level (0.08 degrees) but the camera to IMU rotation is unmeasured, so it is not used for the pose. Camera pitch 53.7 degrees down;
   - for a roughly level camera (pitch under 45 degrees), `--up-hint image-up` picks the plane group whose normal points most toward image up instead of the group with the most inliers. Without it, a level view of a wall with boxes in front was read wrongly: the wall and the box fronts parallel to it outvoted the floor (35,000 and 5,200 inliers against 18,900), giving a camera 1.04 m up and pitched 76 degrees. With the hint the same capture gives 0.359 m and 14.2 degrees, matching a capture of the same rover a few minutes earlier (0.359 m, 14.9 degrees);
   - organized-grid mesh at a 2 pixel stride, with no triangle across a depth jump (126,287 triangles), vertex colours from the colour median;
   - OpenUSD stage: Z up, metres, the mesh, a static triangle-mesh collider (the render mesh itself, or a separate invisible mesh at an 8 pixel stride, 6,952 triangles), and a camera at the capture pose with the real intrinsics.
3. **Checks in Isaac Sim** (`isaac/scan_to_twin/check_scan_twin_isaac.py`): stage checks; depth re-rendered from the twin camera and compared pixel by pixel with the real median depth; 5 cm cubes (0.1 kg) dropped from 0.10 m onto flat, fully scanned patches of floor and desk top, 4 s at 60 Hz.

```bash
# on the jetson-orin-nx (user space), then copy the folder to /mnt/backup/scan_to_twin/captures/
bash isaac/scan_to_twin/capture/run_capture.sh /tmp/s2t_cap1 --timeout 60

# on the workstation
uv run --no-project --with usd-core --with numpy --with scipy python isaac/scan_to_twin/build_scan_twin.py \
    --capture /mnt/backup/scan_to_twin/captures/2026-12-08_static_a \
    --out /mnt/backup/scan_to_twin/twins/2026-12-08_static_a_col8 --collider-stride 8
OMNI_KIT_ACCEPT_EULA=YES /mnt/backup/isaacsim-6.2/venv/bin/python isaac/scan_to_twin/check_scan_twin_isaac.py \
    --twin /mnt/backup/scan_to_twin/twins/2026-12-08_static_a_col8 \
    --out reports/scan_to_twin/scan_check_2026-12-08_static_a_run7_col8.json \
    --cubes-per-surface 8 --floor-flat-tol 0.02 --drop-height 0.10
```

## Results (run 7, final)

| Check | Dense collider (126,287 tris) | Coarse collider (6,952 tris) |
|---|---|---|
| Stage open in Isaac Sim | 0.23 s | 0.22 s |
| Metres, Z up, collider, camera | pass | pass |
| Real pixels the twin re-renders | 95.85 % | 95.85 % |
| Depth error, median / mean absolute | 0.0 / 0.69 mm | 0.0 / 0.69 mm |
| Depth error, mean signed (bias) | -0.09 mm | -0.09 mm |
| Depth error, 95th / 99th percentile | 4.1 / 8.0 mm | 4.1 / 8.0 mm |
| Pixels within 5 mm | 95.3 % | 95.3 % |
| Best render shift, searched over ±3 px in 0.5 px steps | (0, 0) | (0, 0) |
| Cubes resting on the scan | 10 of 10 | 10 of 10 |
| Floor cubes, rest minus expected | +4.2 to +8.4 mm | -2.2 to +5.7 mm |
| Desk cubes, rest minus expected | +1.8, +2.4 mm | +1.9, +2.2 mm |

The real depth is in whole millimetres, so a median of 0.0 means most pixels agree exactly. Floor cubes rest above the patch's median height because the floor is carpet: a cube settles on the high points under it, and the coarse collider smooths those out. Every value in this table is read from `scan_check_2026-12-08_static_a_run7_{dense,col8}.json` (run 7 repeats run 6 with the mean absolute error and the shift search recorded; all other values are identical). Records, build records `twin_build_2026-12-08_static_a{,_col8}.json`.

## Issues log (every run kept)

| Run | What happened | Cause | Fix |
|---|---|---|---|
| capture 1 | Script exited at once | `set -u` before sourcing ROS 2 setup files, which read unset variables | `set -u` after sourcing |
| capture 1 | Drivers kept running after the capture | teardown matched the wrong process names | teardown names the container and agent; re-tested after the change with a short capture on the board: no driver or agent process remained |
| 1 | Depth error 6.55 mm median, 21.6 mm p95, growing with range | vertical aperture offset had the wrong sign: the offset was applied in the wrong direction, so the render sat about 2 x (cy - H/2) pixels off the real image; found by a one-off shift search | sign flipped (run 2 onward: p95 5.9 mm) |
| 1 | 1 of 3 cubes fell out of the world; no floor patch found | see run 3; floor flatness limit 10 mm too tight for carpet at 1.4 m range | floor limit 20 mm |
| 2 | 2 of 13 fell at 0.25 m without CCD, 3 of 13 at 0.10 m with CCD | not tunnelling: CCD made it no better | trajectories recorded (run 3) |
| 3 | Same spots fail with dense and coarse colliders; cubes land, rest about 10 steps, then fall with about 1.1 m sideways drift | the drop-point picker checked for nearby vertices, not for surface under the whole cube: fallen cubes had 36 to 55 percent of their footprint on scanned surface and tipped into holes (masked arm, occluded areas, nothing scanned below) | picker now requires every one of 361 downward rays over a 9 cm square to hit the collider |
| 4 | Coarse collider: no drop point found | flatness was tested on the coarse collider's sparse vertices (fewer than 30 within 4 cm) | flatness on the dense render mesh, coverage on the collider |
| 5 | USD's own camera math put points 2 px right of the pinhole; renderer best shift was 1 to 1.5 px left and 0.5 px down | horizontal offset sign also wrong, and OpenCV puts pixel i's centre at i while USD's film puts it at i + 0.5; the vertical aperture also used fx for fy | both offsets from (c + 0.5) with corrected signs, vertical aperture from fy; unit test checks the USD frustum to 0.01 px |
| 6 | p95 5.9 to 4.1 mm | | final |
| 7 | Same as run 6, with the mean absolute error and the shift search now written to the record: best shift (0, 0) | | record only |

## Optimizations, measured before and after

| Change | Before | After |
|---|---|---|
| Vertical offset sign (run 1 to 2) | 6.55 mm median, 21.6 mm p95, 40.4 % within 5 mm | 0.0 mm median, 5.9 mm p95, 93.9 % within 5 mm |
| Half pixel, horizontal sign, fy (run 5 to 6/7) | 5.9 mm p95, 93.9 % within 5 mm | 4.1 mm p95, 95.3 % within 5 mm, 0.69 mm mean absolute, best shift (0, 0) |
| Separate coarse collider | 126,287 collider triangles | 6,952 triangles (18 times fewer), same 10 of 10 resting; floor rest heights spread 7.9 mm against 4.2 mm on the dense collider (coarser surface, wider spread) |
| Full-coverage drop points (run 3 to 5) | 2 or 3 of 13 cubes lost | 0 of 10 |

## LiDAR cross-check: not possible with this capture

The plan was to drive a simulated LiDAR through the twin and compare it with the real `/scan0` and `/scan1`. Using the vendor's TF table (LiDARs 0.125 m above `base_link`, not a calibration), the LiDAR plane sits about 0.92 m above the floor in this scene. With the camera pitched 54 degrees down, the twin has no surface above 0.90 m, so the two sensors share nothing to compare. A capture with the camera raised or pitched up (the arm moved by hand, with someone present) is needed; the capture already records both LiDARs for it.

## Tape-measure check: a floor capture with three boxes

**Status: measured against a tape, two captures, widths and distances agree to within 0.6 cm.** Second scene, 2026-12-08: the rover on carpet facing a wall about 1 m away, three near-cubic cardboard boxes (tape: 6.75 to 6.875 in, 17.1 to 17.5 cm on each side) on the floor in front of it, the middle box square to the camera, nobody in view. The arm was raised for this scene with one slow single-joint command (wrist joint 20 to 40 degrees, 3 s, sent once on `/arm_joint`), so the camera looks 14 degrees down. Two captures a few minutes apart (`static_e`, `static_f`) were built with `--up-hint image-up` and measured with `isaac/scan_to_twin/measure_boxes.py` (records `box_measure_2026-12-08_static_{e,f}.json`). Tape readings are by hand to about an eighth of an inch.

| Quantity | Tape | Twin, static_e | Twin, static_f |
|---|---|---|---|
| Camera height above the floor | 14 in (35.6 cm) | 35.95 cm | 35.87 cm |
| Camera to the front of the middle box (horizontal) | 18 in (45.7 cm) | 45.18 cm | 45.11 cm |
| Middle box, width of the face toward the camera | 17.1 to 17.5 cm | 16.79 cm | 16.92 cm |
| Box heights (three boxes) | 17.1 to 17.5 cm | 16.28 to 16.58 cm | 16.12 to 16.63 cm |

- Height, distance and width agree with the tape to between 0.2 and 0.7 cm; the two captures agree with each other to 0.1 to 0.5 cm.
- Box heights read 0.5 to 1.4 cm short. The twin's floor is the fitted top of the carpet pile, and the boxes press into the pile, so part of each box is below that plane. That is the likely cause; the pile depth has not been measured.
- The tape distances were taken from the camera by hand, so the reference point on the camera housing is approximate (the twin measures from the optical centre).
- Images of this scene are not published: the boxes carry a manufacturer's branding.

## Related work: SimNet++ (TUM, December 2026)

[SimNet++: From Real Captures to Physically Interactive Worlds](https://arxiv.org/abs/2612.13621) (Quan Meng, Snehal Jauhri, Angela Dai, Technical University of Munich; arXiv, submitted 8 December 2026; [project page](https://kaldir.vc.cit.tum.de/simnetpp/)) turns the ScanNet++ captures, 1,006 real indoor scenes, into physically interactive simulation scenes that keep the real clutter: objects split into parts, articulations with joint axes and limits, materials, mass, density and friction, support relations and grasps. The paper exports each scene as an executable MJCF model and validates it in MuJoCo. Its physical parameters are inferred, not measured ("unobserved structure and physical parameters are inferred, rather than manually measured ground truth"). The dataset is listed as coming soon; no data licence is stated yet.

How it relates to this path:

- Same direction, different scale and goal. This path builds one twin from one rover capture and checks it against the real depth (0.69 mm mean) and a tape; SimNet++ goes from many dense captures to whole scenes with movable parts and inferred physics. Its scenes would show what this twin lacks: object separation, articulation and per-object physical properties (ours is one static collider).
- A possible test set once released and licensed: convert a few SimNet++ scenes from MJCF to OpenUSD and run them through `check_scan_twin_isaac.py`-style checks (drops, rest heights) in Isaac Sim 6.2, to see whether scenes validated in MuJoCo stay stable under PhysX. Not started; nothing here is measured.
- Its inferred mass and friction are a reminder for this report: a twin that matches the geometry is not yet matched in physics. Any physical property this path adds should be measured (a scale, an incline test) or labelled as inferred.

## Next

- Measure the carpet pile depth beside a box to confirm the height shortfall, and repeat the tape check on a hard floor.
- The LiDAR cross-check on the box scene, where the LiDARs and the camera see the same boxes and wall.
- A capture where the camera sees the LiDAR plane, for the sensor cross-check.
- Multi-view capture for coverage and a Gaussian-splat twin (Isaac Sim 6.2 ships `omni.kit.converter.gsplat`).
- When the SimNet++ data is released, read its licence; if it allows, a PhysX stability check on a few of its scenes converted from MJCF to OpenUSD (see Related work above).

## CAD/BIM path: an IFC building model to a simulation-ready twin

**Status: measured on two open sample models, simulation checks only.** buildingSMART's `Building-Architecture.ifc` (IFC4, lengths in millimetres, 142 KB; CC BY 4.0, buildingSMART International, [Sample-Test-Files](https://github.com/buildingSMART/Sample-Test-Files)) converts in 1.9 s with the HOOPS converter in Isaac Sim 6.2. All 12 solid elements are found by their IFC GlobalId and match an IfcOpenShell reference exactly (bounding box, area and volume). A simulated LiDAR in both rooms, 1,440 PhysX ray casts on the twin's colliders, agrees with ray casts on the IfcOpenShell geometry on every beam (same hit or miss, largest range difference 0.003 mm), and 7 of 7 cubes dropped in the rooms rest on the floor slab at exactly the expected height. `Building-Hvac.ifc` (ducts and terminals) also matches 5 of 5 elements.

What this does not establish: conversion of curved or B-rep geometry. Every buildingSMART Simple-Scene model checked (architecture, HVAC, plumbing) stores flat extrusions or triangulated face sets, so the two kernels had no tessellation to disagree on, and a zero difference is the expected result of a lossless chain. Materials and physical properties (mass, friction) are not assigned from the BIM data; the colliders are static. "Simulation-ready" here means the checks below pass; the twin has not been through NVIDIA's asset or SimReady validators.

### Pipeline

| Step | Script | What it does |
|---|---|---|
| Reference | `isaac/scan_to_twin/cad/ifc_reference.py` (IfcOpenShell 0.9.0) | tessellates every product in metres and world coordinates; per element bounding box, area, volume; spaces with centroid and floor height; lists products skipped and why |
| Convert | `isaac/scan_to_twin/cad/convert_ifc_isaac.py` (Isaac Sim 6.2, `omni.kit.converter.hoops_core-512.2.1`) | the File > Import conversion as a script: metres per unit 1.0, Z up, IFC metadata kept on the prims |
| Compare | `isaac/scan_to_twin/cad/compare_cad_twin.py` | matches prims to IFC elements by GlobalId; compares bounds (5 mm), area and volume (1 percent) |
| Prepare | `isaac/scan_to_twin/cad/prepare_cad_twin.py` | writes `twin.usda` = a physics overlay layer over the converter's file, which is left untouched: PhysicsScene, static triangle-mesh colliders on physical elements, air volumes hidden, survey markers deactivated |
| Check | `isaac/scan_to_twin/cad/check_cad_twin_isaac.py` (Isaac Sim 6.2, PhysX) | stage checks; per room a 720-beam planar LiDAR at 1 m, PhysX against trimesh on the reference; cube drops on the floor slab |

```bash
P=/mnt/backup/scan_to_twin; ISAAC="OMNI_KIT_ACCEPT_EULA=YES /mnt/backup/isaacsim-6.2/venv/bin/python"
$P/venv_ifc/bin/python isaac/scan_to_twin/cad/ifc_reference.py --ifc $P/cad/src/Building-Architecture.ifc --out $P/cad/reference
env $ISAAC isaac/scan_to_twin/cad/convert_ifc_isaac.py --input $P/cad/src/Building-Architecture.ifc \
    --output $P/cad/converted/building_architecture.usd
$P/venv_ifc/bin/python isaac/scan_to_twin/cad/compare_cad_twin.py --usd $P/cad/converted/building_architecture.usd \
    --reference $P/cad/reference/reference.json --out reports/scan_to_twin/cad_compare_building_architecture.json
uv run --no-project --with usd-core python isaac/scan_to_twin/cad/prepare_cad_twin.py \
    --converted $P/cad/converted/building_architecture.usd --out $P/cad/twin --exclude-name origin --exclude-name geo-reference
env $ISAAC isaac/scan_to_twin/cad/check_cad_twin_isaac.py --twin $P/cad/twin --reference $P/cad/reference \
    --out reports/scan_to_twin/cad_check_building_architecture_run1.json
```

### Results

| Check | Building-Architecture.ifc | Building-Hvac.ifc |
|---|---|---|
| Conversion time (HOOPS, Isaac Sim 6.2) | 1.89 s | 1.35 s |
| Stage units after conversion | metres, Z up (source in millimetres) | metres, Z up |
| Solid elements found by GlobalId, with geometry | 12 of 12 | 5 of 5 |
| Bounding box within 5 mm, area within 1 % | 12 of 12 (all differences 0.0) | 5 of 5 |
| Colliders authored (physical elements only) | 9: floor, 4 walls, 2 roof slabs, kitchen, sand bed | not prepared |
| Twin stage open in Isaac Sim | 0.14 s | |
| LiDAR, living room, 720 beams | 381 hits in both; hit or miss agrees on 720 of 720; range difference median 0.0, max 0.002 mm | |
| LiDAR, entry hall, 720 beams | 365 hits in both; 720 of 720 agree; max 0.003 mm | |
| Cubes resting on the floor slab | 7 of 7, rest error 0.0 mm, no drift | |

**Can the checks fail?** Negative controls: with one outer wall's collider removed (`prepare_cad_twin.py --exclude-name "house - outer wall - house left"`, checked with `--expected-prepare` pointing at the full twin), PhysX hits 185 and 171 beams against 381 and 365 on the source, and hit or miss agrees on only 72.8 and 73.1 percent of beams (`cad_check_building_architecture_negative_control.json`). In `tests/test_cad_twin.py` the comparison flags a 1 cm shift and an inside-out mesh. Run 2 (`cad_check_building_architecture_run2.json`) repeats run 1 with the final script: same results.

About half the beams miss because the sample house is open on one side; both kernels and PhysX agree on which. The chimney and the roof container carry no geometry in the source file (both kernels agree); the converter keeps them as empty prims. Records: `cad_reference_*.json`, `cad_convert_*.json`, `cad_compare_*.json`, `cad_prepare_building_architecture.json`, `cad_check_building_architecture_run1.json`.

### Issues log

| What happened | Cause | Fix |
|---|---|---|
| Converter warned that `dMetersPerUnit`, `iUpAxis`, `bConvertMetadata`, `bConvertHidden` and later `convertHidden` are deprecated | old option names | current names `sceneOpMetersPerUnit`, `sceneOpUpAxis`, `convertMetadata`; `convertHidden` dropped (default filter) |
| A first look showed the roof slabs 0.21 m wider than the reference | that look used authored extents: the axis-aligned box around a rotated, sloped slab is larger than the slab | compare the meshes themselves; the slabs match exactly |
| The overlay first wrote no physics at all | three causes in turn: stage metadata set on the overlay instead of the root layer (error); a `Usd.PrimRange` used as a temporary, so its iterator yielded nothing; every element carries metadata for its IFC occurrence and its IFC type object, and the type's GlobalId was read | metadata on the root layer; the range kept alive; the occurrence preferred over `...TYPE` (test in `tests/test_cad_twin.py`) |
| Still no colliders | every element is an instanceable prim; its mesh lives in a prototype where nothing can be authored | the overlay makes the 12 element prims ordinary prims |
| Deactivating the rooms would have removed the kitchen | in the converted hierarchy furniture is a child of its IfcSpace | spaces and zones are hidden without collision, not deactivated; only the survey markers are deactivated |

### Next

- A model with curved or B-rep geometry (swept pipes, revolved fittings) to measure the tessellation difference between the HOOPS and IfcOpenShell kernels.
- Materials and friction from the IFC material layers; mass from element volume and density.
- The same checks on a scan of a building that has a BIM model, so scan and CAD twin can be compared with each other.
