# Fault modelling port (Python `datagenerator/Faults.py` → Rust `synthoseis-geo::faults`)

First slice of the *geology realism* track: the Rust pipeline can now insert
legacy-style ellipsoidal faults into the geology, displace the layer labels
(and any continuous volume such as geologic age), and write a binary
`fault_labels` volume into MDIO. Faulting is **off by default**
(`FaultConfig::count == 0`), and with it off every existing output stays
bit-identical (a test pins hashes recorded on master `9c0614c`).

## What the legacy code does (per fault, `Faults.build_faults`)

1. **Ellipsoid** (`rotate_3d_ellipsoid`, `create_ellipsoid`). Voxel coordinates
   are rotated about the array origin, around the strike axis
   `(sin(π−dip), cos(π−dip), 0)`, by `θ = atan2(tilt·r, nz)`. Here `r` is the
   distance from the ellipsoid origin `(x0, y0)` to the cube centre. The level
   set is `Σ (p′−o)² / axes²`, with the semi-axes and `z0` scaled by `infill = 10`.
   Voxels with a level below 1 are the hanging wall.
2. **Fault surface** (`get_fault_plane_sobel`). This is the sum of `|sobel|` of
   the hanging-wall indicator along the three axes, divided by a 5³ maximum
   filter and thresholded at 0.5. An exact 0.5 stays 0.5.
3. **Centre** (`get_fault_centre` → `get_middle_z`). Pick a random surface voxel
   below the seabed that is near the middle inline.
4. **Displacement** (`xyz_dis`).
   - Vertical profile: a `general_gaussian` of length `nz + 2·int(10σ)` with the
     peak rolled to the centre sample. It is then rolled down in steps of 5 until
     it is ≤ 1 at the seabed, or until it gives up after `nz − wb` samples.
   - Lateral profile: a 2-D gaussian with variance `16000·(0.0013·int(throw))^1.3258 / L(34)`
     and `vy = coef·vx`, rotated by `atan2` of the centre position and re-rolled
     so that its argmax lands on the centre.
   - The displacement is `d = inside ? lateral·vertical : 0`.
   - Hockey-stick drag applies when throw ≥ 29.75.
5. **Composition** (`apply_xyz_displacement`, `reassign_*`). A trace-wise
   lookup `F ← interp(clip(k − d), F)` is accumulated across faults. The label
   level `L` is carried by the same interpolation, re-binarised (below 0.25 → 0,
   0.25 to 1 → 1), and incremented by `seg > 0.25 && d > 1`. The final mask is
   `L > 0.05`, and the faulted age is `interp(F, age)`.

## Python → Rust mapping

| Python (`datagenerator/Faults.py`) | Rust (`rust/synthoseis-geo/src/faults/`) |
|---|---|
| `_fault_params_random`, `rng.uniform` draws for σ, p, coef in `xyz_dis` | `params.rs`: `RandomFaultConfig`, `sample_random_faults`, `FaultRng` (SplitMix64, one forked stream per fault) |
| per-fault parameter tuple (`x0,y0,z0,a,b,c,dip,strike,throw,tilt`) | `params.rs`: `FaultParams::from_legacy` (+ `with_profile`, `with_center`, `with_lateral_offset` for replay) |
| `rotate_3d_ellipsoid`, `create_ellipsoid` | `model.rs`: `FaultGeometry::{new, value, inside}` (Rodrigues rotation, evaluated per voxel) |
| `get_fault_plane_sobel` (sobel + `maximum_filter`) | `segments.rs`: `segment_block` (tile-local, analytic 3-voxel halo recomputed from `FaultGeometry`) |
| `get_fault_centre`, `get_middle_z` | `model.rs`: `survey_surface` (streamed tile pass), `middle_candidates`, `resolve_fault` |
| `xyz_dis` vertical gaussian, seabed taper loop | `model.rs`: `taper` / `vertical_profile` (legacy, exact), `vertical_profile_mode` + `ReachMode` (see [Vertical reach](#vertical-reach-reachmode)), `ResolvedFault::{seabed_roll, sigma_used, seabed_ok, reach_rescued}` |
| `xyz_dis` lateral gaussian + `ndimage.rotate` + re-roll | `model.rs`: `throw_variance`, analytic `LateralGaussian` (closed form, no rotated raster) |
| `apply_xyz_displacement` (`np.interp`) | `apply.rs`: `interp_uniform`, `interp_trace_into` (numpy semantics, f32 rounding) |
| label-level update and `> 0.05` threshold | `apply.rs`: `FaultModel::compute_tile` → `FaultTile { lookup, mask, segment_id }` |
| faulted age / facies (`interp(F, age)`) | `FaultModel::apply_to_volume_f32`; categorical labels use `apply_to_labels` / `remap_nearest` (nearest sample) |
| `faulted_depth_maps` | `horizon_depth_from_age` (inverse of the faulted age per trace; used by the parity test) |
| `fault_planes` → `fault_segments` output | MDIO variable `data/fault_labels` (u8 0/1), `synthoseis-io` `write_fault_labels_chunk` / `read_fault_labels_u8` |

Pipeline wiring (`rust/synthoseis-core`):

- `E2eConfig.faults: FaultConfig { count, throw_min, throw_max, legacy_reach }`
  (`legacy_reach: false` by default = `ReachMode::FitColumn`).
- `fault_model(cfg)` resolves the faults once. Its seed is
  `cfg.seed ^ FAULT_SEED_SALT`, and the seabed is the top toy horizon.
- `generate_labels` applies the fault model to the labels.
- `generate_fault_labels` produces the fault mask.
- Tile-wise `fault_labels` writes are wired into chunked, streaming,
  strip-stitch and multiprocess runs, each verified against the single-worker
  reference.
- CLI: `synthoseis run --e2e --chunked --faults N [--shape NI,NJ,NK]`.

## Memory and tiling design

- **Global state is tiny.** It holds only the resolved per-fault parameters:
  geometry, centre, the vertical profile (`nz` floats) and the lateral
  gaussian constants.
- **Resolving a fault** (choosing its centre) needs the set of surface voxels
  below the seabed. That set comes from `survey_surface`, a streamed pass over
  16×16 column tiles that computes the sobel/max-filter segments of the
  analytic ellipsoid with a recomputed halo. Its memory is O(tile + surface),
  never O(cube).
- **Faults are resolved independently and composed in order.** Like the
  legacy loop, each fault's centre and taper come from its own ellipsoid and
  the original seabed. Composition stacks the per-trace lookups in fault
  order: fault *n* displaces the output of faults 0…n−1.
- **Voxel values are local.** Every voxel's displaced value, mask bit and
  segment id is a pure function of the global fault parameters and the
  (i, j) column. `compute_tile(i0..i1, j0..j1)` needs only a 3-voxel analytic
  halo. The result is independent of tile size, worker count and order. Tests
  cover chunk shapes {32², 8², 5×7, 1×32, 16×3×24}, 4-thread strips, strip
  stitch with 4 workers, and multiprocess with 3 workers.

## Parity vs the legacy Python

`tests/fixtures/generate_fault_cubes.py` runs the real `Faults.build_faults`
and `apply_xyz_displacement`, using stub cfg/vols and a recording RNG. It
records the explicit fault parameters plus the draws (centre, σ, p, coef), so
both sides get identical parameters and the random draws are bypassed.
`rust/synthoseis-geo/tests/faults_parity.rs` replays them.

| Set | Cases | Mask IoU / agreement | Horizon depth max abs diff |
|---|---|---|---|
| committed fixture (32×32×48, 4 cases, 1–3 faults, one all-skipped) | 4 | **1.0 / 1.0** (2109, 3594, 2864, 0 voxels) | 5.0e-5 samples (the fixture's 4-decimal rounding); faulted age 4.8e-7 (≈1 f32 ulp) |
| 60-seed sweep (48×48×64, not committed), replay mode | 30 with faults, 118,116 fault voxels | **1.0 / 1.0 in every case** | worst 5.2e-5 samples, 100 % within 0.01 |
| committed tall fixture `fault_cubes_tall.json` (16×16×640, 2 cases, 3 active faults), **default `FitColumn` mode**, replay | 2 | **1.0 / 1.0** (7213, 1466 voxels) | 4.9e-5 samples |
| 40-seed tall sweep (16×16×640, not committed), default mode, replay | 31 with faults, 88,522 fault voxels | **1.0 / 1.0 in every case** | 100 % within 0.01 in 30/31; `tall_8` 0.50 (numpy SIMD `exp`, below) |
| same sweep, analytic lateral argmax (no replay) | 31 active faults | masks identical | 9/31 faults choose the other half-pixel argmax: worst 0.135 samples |

**Known, explained mismatch (analytic mode only).** The legacy lateral
gaussian is centred between pixels and then rotated with a cubic spline.
Opposite pixel pairs `(±½, ±½)` are exactly symmetric, so the argmax always
ties analytically. Python breaks the tie through spline round-off, which is
not reproducible from first principles. Rust picks the first candidate in
row-major order (numpy `argmax`). As a result the lateral displacement surface
can sit one pixel over, which changes horizon depths by ≤ 0.14 samples and
leaves the masks unchanged. The parity harness replays Python's actual choice
through `FaultParams::with_lateral_offset`, and then all quantities match.

**Vertical-profile argmax (fixed in the reach PR).** Python rolls the
vertical gaussian by `centre + g.argmax() + roll_int`. For large σ and p the
gaussian has a plateau of samples that are exactly `throw` in f64, and
`argmax` returns the *first* one. The port used the analytic centre, which
put the profile peak a few samples too deep on tall cubes (masks off by
~0.4 %, horizons by up to 0.9 samples on `tall_5`). `taper` now walks left
across the plateau like `argmax`. On short cubes the profile is flat across
the column, so the committed fixture and sweep were unaffected.

**Platform note: numpy's SIMD `exp`.** Where the plateau ends depends on
whether `exp(-y)` rounds to exactly 1.0 for tiny `y`. numpy 2.x on AVX-512
returns `0.9999999999999999` for `y ≥ 4.51e-17` (0.8125·2⁻⁵⁴), while libm (and
Rust) round correctly to 1.0 up to 2⁻⁵⁴. So on rare draws the legacy output
itself depends on the CPU. In the 40-seed tall sweep one case (`tall_8`, σ=280,
p=4.7) has its plateau one sample longer in Rust. Its masks are still
identical, and its horizons differ by ≤ 0.5 samples. The port keeps the
correctly rounded result.

## Vertical reach (`ReachMode`)

σ for the vertical profile is drawn from `U(10·throw − 50, 300)` samples. The
reach of the profile, meaning the distance from the peak at which the throw
falls to 1 sample, is

```text
R(σ) = σ · (2 ln throw)^(1/(2p))          worst legacy draw: σ=300, p=1.5, throw→35  ⇒  R ≈ 577
```

The legacy taper loop pushes the peak down in steps of 5 until the throw at
the seabed is ≤ 1. It gives up after `nz − wb` samples, so it can only
succeed when the column below the seabed can hold the reach. On cubes with
less than ~582 samples below the seabed it often gives up. The hanging wall
then displaces the whole column, including the seabed and the water, and
`interp(clip(k−d))` smears the top sample down. The result is a slab of
fault-mask voxels in and just below the water column (see the figures).

`ReachMode` (in `FaultModel::resolve_with_mode`, or
`FaultConfig::legacy_reach`):

- **`Legacy`**: exact legacy behaviour. The parity tests use it on the short
  committed fixture, where Python's own taper gives up.
- **`FitColumn`** (default): per fault, the smallest possible intervention.
  1. Run the legacy taper unchanged. If the throw at the seabed ends ≤ 1,
     keep the result as is. **The fault is then bit-identical to `Legacy`.**
  2. Only if the legacy taper gives up, scale σ so that the reach fits the
     column the loop can use:
     ```text
     d_max = (centre_k − 1.5 − wb_max) + 5·floor((nz − wb_max)/5)   # furthest the loop can put the peak below the seabed probe
     σ'    = min(σ, 0.98 · d_max / (2 ln throw)^(1/(2p)))          # R(σ') = 0.98·d_max
     ```
     This is the same as scaling the σ draw by `0.98·d_max / R(σ)`. The
     unchanged legacy loop then runs again with σ'. If it still gives up, σ'
     shrinks by 10 % per try, down to 0.5. If nothing succeeds (no such case
     has been seen), the legacy profile is kept.
  3. Fault mask and segment ids are zeroed where `k < seabed(i, j)`.

  The random draws, geometry, centres and lateral profiles do not change;
  only the vertical profiles of rescued faults change.

**Why the default is legacy-exact wherever legacy works.** Step 1 is the
legacy code path. The clamp in step 3 removes nothing when every taper
succeeds against a flat seabed: once the loop succeeds, the peak lies below
the seabed probe, and above it the profile is monotone and ≤ 1, so no mask
increment happens above the seabed. Later faults only move content down.
The following were measured, not only argued:

- On the committed tall fixture and a 40-seed tall sweep (16×16×640),
  `FitColumn` equals `Legacy` bit for bit (mask and faulted age) with 0 rescues.
  It therefore matches Python equally well (table above).
- On pipeline cubes 24×24×704 (seeds 4 and 10, a mapped seabed; this is a
  test) and 48×48×704 (seeds 1–10), there were 0 rescues, identical masks, and
  0 fault voxels above the seabed in `Legacy` itself.
- On the short fixture and the 60-seed 48×48×64 sweep, all 31 active faults
  are rescued. Every taper succeeds, no mask voxel sits above the seabed, and
  the results are tiling-invariant.

**Before and after** (`faults_demo`, 96×96×128, 4 faults, mapped seabed from
0.5 to about 14 samples):

| seed | legacy fault voxels (above seabed) | `FitColumn` fault voxels (above seabed) | rescued faults | voxels removed by the clamp itself |
|---|---|---|---|---|
| 4 | 74,098 (3,879) | 64,985 (0) | 4/4 | 0 |
| 10 | 63,903 (2,708) | 61,248 (0) | 4/4 | 0 |

The σ fit alone removes the whole slab. The clamp is a safety net for mapped
seabeds, where a column with fault segments but no surface voxel can sit
deeper than `wb_max`.

## Legacy behaviours kept on purpose (worth a decision)

- **Random draws often miss or go flat.** Many random draws miss a small cube
  entirely and are skipped (`FaultSkip`). Some produce near-horizontal
  "faults" (detachments).
- **Rescued faults keep the legacy shift rule.** σ' is the *largest* σ that
  still lets the unchanged loop clear the seabed. The loop therefore still
  rolls the peak down, often by about 100 samples on a 128-sample cube, so the
  maximum throw can sit near or below the cube bottom. Fitting σ so that the
  peak stays at the chosen centre (zero shift) would be the alternative. It is
  not the default because it departs further from the legacy σ distribution.

## Fault labels and salt

With a salt body (layered geometry), `data/fault_labels` is fault AND NOT
salt: faults die out against salt, and labels inside it have no seismic
expression. The sediment displacement is unchanged.
`--fault-labels-through-salt` reproduces master 2b3850ba. See
[salt-bodies.md](salt-bodies.md#fault-labels-and-salt).

## Overlapped writer

Up to master f3720fb2, the overlapped writer (`run_e2e_streaming_overlapped`)
wrote no `data/fault_labels`. This affected the library only, because the CLI
rejects `--faults` with `--overlap`. It now writes them on the depth-sample
axis after flushing the angle-stack and label chunks, one fault tile per
chunk footprint (`pipeline_overlap_faults.rs`). The tiles are salt-masked
like every other path, or unmasked with `fault_labels_through_salt`, and
checked against `generate_fault_labels`.

This depth pass runs only on the legacy depth axis (`TimeConfig::legacy()`,
`--legacy-depth-as-time`). In time mode, the default since PR #39, the
overlapped writer already writes masked output-domain (time) fault labels in
its producer loop. The depth pass is guarded with `if !time_mode`, because
its depth tiles would otherwise overwrite them.

`FaultConfig::overlap_legacy_no_fault_labels` (library only) skips this
step. Its depth-axis stores are byte-identical to those written by a master
f3720fb2 or d51ab237 build, except the creation timestamp. In time mode the
switch has no effect, and the store equals d51ab237 either way.

## Fault heave (default; spec-fault-kinematics 7a)

Faults now slip down the dip of the drawn surface instead of straight down.
For a throw `d` (samples) at a surface voxel with voxel-space dip tangent
`tan δ_v`, the hanging wall also moves sideways by the heave
`d / max(tan δ_v, tan δ_min,v)` bins, down-dip, where
`tan δ_min,v = tan δ_min · bin / dz` is the dip floor (`--fault-min-dip`,
default 30°, allowed 15-60). Because the hanging wall moves away from the
footwall, a horizon map shows a gap (heave gap) along each fault.

- Each output voxel gathers its source position through the faults from
  youngest to oldest (`FaultModel::gather`), so crossing faults compose and
  older fault labels move with younger hanging walls.
- Layer labels, partial-voxel fractions, rock physics (net-to-gross,
  exhumation, unconformity marks) are read at the continuous source position
  (maps bilinear; per-column draws at the nearest source column).
- Fault labels are a closed-form band `|f − 1| / |∇f| ≤ 1` voxel around the
  surface (`LABEL_BAND_VOXELS`).
- Tiles carry a lateral halo `ceil(Σ t_max / tan δ_min,v) + 2` (19 for one
  fault at the defaults; the throws of all faults are summed because a
  gather path can cross several hanging walls), so the output does not
  depend on `--chunk-i/--chunk-j`. Labels and volumes are faulted in place
  strip by strip from a window of the unfaulted rows `[i0 − H, i1 + H)`
  (a full-`nj` strip of `tile_i + 2H` rows);
  every source read is asserted to lie in the tile plus halo, and the cube
  is never copied whole.
- The fault model lives in the geometry cache with a bounded gather cache
  of the last `GATHER_CACHE_TILES` (4) tiles, filled by the tile consumers
  (labels, time-mode labels, partial voxels); rock physics
  (`column_sources`) reads a cached tile or gathers the column. Memory is
  fixed by the tile size, not the cube (max RSS at `--chunk-i/j 32`,
  ×256, 4 faults: master 134 / 491 MB at 128² / 256², heave 173 / 541 MB;
  it was 243 / 901 MB with a whole-cube cache). Test:
  `kinematics_tests.rs::gather_cache_memory_is_bounded_by_the_tile`.
- Salt is stationary: the body is emplaced after faulting (fault ∧ salt = 0
  in every output). Since roadmap 7d the salt drag is applied after the
  fault gather (per-column warp of the faulted labels), so no sediment voxel
  takes the salt-dragged layers hidden under the body: exposure is 0 on
  seeds 1–20 at 128×128×256, 4 faults (master: 414,581 voxels, mean 0.52% of
  non-salt; seed 1 1.30%). `--legacy-salt-fault-order` restores master
  481805cc. Tests: `fault_heave.rs::salt_is_stationary_under_heave`,
  `salt_fault_order.rs` (exposure, stair index, stretch, drag knots, far
  field, Jaccard, output masks).
- Faults remain single-worker `--e2e --chunked` only.

`--legacy-fault-kinematics` restores the vertical-only lookup of master
ce905d9e byte for byte. `--fault-min-dip` with the legacy switch, either flag
without `--faults`, or a dip outside 15-60 exits with status 2.

Evidence (seeds 1, 7, 13, 128x128x256, `--faults 4`):
`cargo run --release -p synthoseis-core --example heave_evidence` and
`examples/plot_heave_evidence.py` (see the example header). Heave at peak
throw over seeds 1-20 (`heave_at_peak_throw`, spec §2/§6.4) is
p5/50/95/max 1.2/4.9/11.3/14.5 bins after the 30° floor; checked by
`fault_heave.rs::heave_at_peak_throw_matches_the_spec` (`--ignored`).

## Fault tips and D–L scaling (default; spec-fault-kinematics 7b)

Every fault (when heave is on) gets an elliptical tip line centred on its plane
centre `c`, measured in the physical tangent basis (strike `s`, dip-direction `t`):

    r² = (s/R_s)² + (t/R_t)²,  R_s = L/2,  R_t = R_s/A (A = 2)
    taper(r) = cos²(πr/2) for r < 1, else 0
    throw(i,j,k) = taper · T_profile[k]          (replaces the 7a Gaussian lateral factor)
    L = (D_max/γ)^(1/n), n = 1,  D_max = T·dz / sin δ_c,  γ ~ logU(0.01, 0.1)

γ is drawn from `FaultRng::new(seed ^ 0xFA17_0000_0000_0002).fork(n+1)`, a stream
separate from the fault-parameter draws, so existing draws are unchanged (this is tested).
The same factor gates fault labels: a voxel is labelled only where taper·profile > 1 sample.

Flags: `--legacy-fault-profile` restores the 7a Gaussian throw exactly (96/96 parity vs
#59 head 1ffac5d1). `--legacy-fault-kinematics` turns everything off (96/96 parity vs master).
`--legacy-fault-profile` without `--faults` exits with code 2. Passing it together with
`--legacy-fault-kinematics` is accepted: legacy kinematics already implies the legacy profile, so
the CLI prints a note and the output is byte-identical to `--legacy-fault-kinematics` alone.

Ambiguities and the defaults picked:
- δ_c is floored at `min_dip` so that sin δ_c > 0 when computing D_max.
- The spec's "D·sinδ ≤ 1" label rule is implemented as vertical throw = taper·T_profile > 1 sample.
- The ellipse is centred at the plane centre `c`, not at the max-throw point.
- Realised aspect ≥ 2: the dip-direction taper multiplies the legacy vertical throw
  profile (the 7a Gaussian in depth), so the slipping patch is no taller than L/2 and
  usually shorter; A = 2 is the tip-line aspect, and the effective strike:dip aspect is ≥ 2.
- D–L slope: n = 1 holds per fault (D_max = γL exactly). A naive population fit of
  log D on log L gives slope ≈ 0.4 (Strata measured 0.38 over 122 faults), because γ spans
  a decade (0.01–0.1) about as wide as D does, and that scatter dilutes the regression.
  So the test regresses log(D_max/γ) on L measured by bisection, which does recover n.

Numbers:
- Closure kept volume (3 faults, 7b vs 7a): 97.98/98.34 % (32²×128), 98.93/98.99 (32²×256),
  99.43/99.49 (64²×256), 99.01/98.90 (128²×256). The 98 % gate is pinned on 7a and the 7b floor is 97.5 %.
- Evidence, 7a→7b, seeds 1/7/13: fault-label Jaccard 0.61/0.75/0.27; 92–96 % of stack voxels change.
- Tip lengths L range from 1.5 to 15 km; seed 7 fault 2 shows both tips inside the cube.
- Tile invariance: chunk 32 vs default chunks give identical decoded arrays for seeds 1/7/13 at 128²×256.

## Optional fault drag (opt-in; spec-fault-drag 7c)

`--fault-drag` adds normal or reverse drag to the vertical slip in the
kinematics stage (fault first, then the salt warp). Off by default:
drag-off output is byte-identical to master b22dbb67 (96/96 configs).

- Zone distance `ρ = |f − 1| / |∇_m f|` (metres), taper
  `g(q) = cos²(πq/2)` for `q = ρ/W < 1`, else 0, with
  `W = ω·D_max` capped at `--fault-drag-max-width-m` (default `3·D_max`,
  400 m).
- Hanging wall `w = +s·β_h·A·g`, footwall `w = −s·β_f·A·g`
  (defaults β_h 0.30, β_f 0.15), with `s = +1` reverse and `−1` normal.
  D8 amplitude: `A = D_c·t(r)`, `t = cos(πr/2)` for `r < 1` on 7b's
  elliptical radius, else 0 (not the cos² throw taper); D_c is the
  fault's centre slip (signed profile value of largest |·|, samples).
  Without a tip line `A = D_c·lat`. Drag stays zero where the throw
  `D_loc` is zero (salt, outside the tip ellipse).
  `--fault-drag-sense auto` picks reverse when the physical dip at the
  fault centre is ≥ 35°.
- Per-fault slope clamp (spec §3, D8):
  `B_f = β·[D_c·(π/2)·cos θ_f·dz/W_f + G_t,f + A_max·max|ΔP|]` with
  `W_f = min(ω·D_max,f, 400 m)`, `G_t,f = (π/2)·D_c·dz·sqrt((ŝ_z/R_s)² +
  (t̂_z/R_t)²)` (bounds |∂A/∂z|, T12 checks it against a finite-difference
  maximum) and the ΔP term kept as before (`G_f = G_t + ΔP` in the summary).
  Both β_h and β_f are clamped per fault so that `B_f ≤ 0.16`; each clamp
  (fault, T_f, W_f, θ_f, G_f, β before and after) is written to the run
  metadata, and the summary lists G_f per fault.
- D9 cluster scale: faults whose drag zones (points with ρ < W and
  D_loc ≠ 0, sampled on a tile-invariant stride grid of ≤ 2^18 points)
  come within `max(W_a, W_b)` of each other form a cluster, taken
  transitively. Each cluster gets `k = min(1, 0.16/ΣB_f)` after the D8
  clamp, applied to β_h and β_f; the metadata lists each cluster (fault
  ids, ΣB_f before, k) and the summary prints `clusters=[...]`.
- G_f (`throw_gradient_bound`) bounds |∂D/∂z| in samples per sample for the
  code's own throw `D = A(x,y,z)·P(z)`: `P` is the vertical profile in
  samples (linear between samples), `A` the 7b tip weight `cos²(πr/2)`, with
  `r² = (s/R_s)² + (t/R_t)²` in metres. So
  `G_f = (π/2)·T_f·dz·sqrt((ŝ_z/R_s)² + (t̂_z/R_t)²) + max_k |P[k+1] − P[k]|`
  (ŝ_z = 0, t̂_z = sin δ). T_f is in samples and R in metres, which is why
  the dz factor appears. The second term covers the vertical profile itself,
  which Strata's elliptical-only form leaves out. Without a tip line the
  bound is `max(1, A_centre)·max_k |ΔP_k|`. Normal sense needs β_h + β_f ≤ 0.9.
- A bottom pad of `P = ceil(β_f·T_max) + 1` samples is filled, so that
  footwall uplift reads real strata at the cube bottom.
- Flags: `--fault-drag-hw`, `--fault-drag-fw`, `--fault-drag-width`,
  `--fault-drag-max-width-m` and `--fault-drag-sense`. They are rejected
  without `--fault-drag` and under `--legacy-fault-kinematics`. The run
  prints a `fault drag:` summary line.
- Tests: `synthoseis-geo/src/faults/drag_tests.rs` (planar analytic T1,
  T2, T8, T10–T12, the D9 cluster radius, the pad check) and
  `synthoseis-core/tests/fault_drag.rs` (T4–T7, T9, T13, T14). T4: drag-on
  inverted columns ≤ drag-off per seed and sense, zero tolerance. T14: on
  single-fault windows (no other zone within W) with drag-off read slope
  < 0.6, drag-on read slope ≥ 0.5.

## Deferred (follow-ups)

- Older fault-plane labels are dropped where a younger fault skips over them,
  and the youngest fault wins. This has been read from the code for both
  legacy and heave, but has not been confirmed by a legacy run.
- Fault drag (7c): bars that miss at the branch head are reported on
  the PR with measured values (T14 on seed 3). Drag of properties and stacks outside the
  zones is not checked separately, only labels. The auto sense picks
  normal on most default faults (their physical dips are under 35°).

- Salt-flank fragments under heave: done in roadmap 7d (drag after
  faulting, `salt_fault_order.rs`). The stair and Jaccard bars use the
  references of the Strata ruling at e35b2b76 (see `salt-bodies.md`): stair
  index against B = faults-off + faulted-undragged − flat (faults-off
  ignores fault-made stairs; seed 15 0.989, sum 0.961 at c080c695), Jaccard against an
  independent post-fault drag (master drags before faulting; min 0.9825,
  mean 0.9953). Time-mode salt/fault label masks are the depth masks
  through the new TWT (`time_masks_are_depth_masks_through_new_twt`).
- Hockey-stick drag zone (throw ≥ 29.75). Faults are flagged
  `hockey_stick_deferred`, and the default throw range 5–29 avoids it.
- Fault intersections volume and dilation; `fault_intersections` output.
- Throw and azimuth volumes; `max_fault_throw` per horizon.
- `improve_depth_maps` onlap and fan fixes; channel interaction. Salt is
  ported (see [salt-bodies.md](salt-bodies.md)), but its drag is applied to
  the unfaulted horizons and the salt body is not faulted.
- Clustered modes: `self_branching`, `stairs`, `relay_ramps`, `horst_graben`.
- Writing `fault_labels` on the `pipeline_overlap` path (its labels are
  already faulted). Forwarding `--faults` / `--shape` to CLI multi-worker,
  overlap and multiprocess children; the library APIs already support these.
- PyO3 exposure. The Python extension (`synthoseis_mdio`) is MDIO I/O only
  today and has no geology-parameter binding pattern yet.
- Bump PyO3 (currently 0.23.5, max Python 3.13) to a release that supports
  Python 3.14, so nightlies and `rust-ci.yml` can drop the
  `actions/setup-python` 3.12 pin once ubuntu-latest's default is safe again.
- `nightly.yml` runs only `--ignored` tests, so the non-ignored bit-exact
  Zoeppritz hash test never ran on the stable job; add it to `nightly.yml`
  after the Zoeppritz denormal-flush fix.
- Faulting real geology once the toy three-layer horizons are replaced.

## How to run

```bash
cd rust
cargo test -p synthoseis-geo            # unit tests + parity vs committed Python fixtures (short + tall)
cargo test -p synthoseis-core --test faults_pipeline
cargo run -p synthoseis -- run --e2e --chunked --faults 4 --seed 4 --shape 48,48,64 --store /tmp/faults.mdio

# Regenerate / extend the Python fixture (needs numpy, scipy, tqdm, ... in a venv)
python tests/fixtures/generate_fault_cubes.py --out tests/fixtures/fault_cubes.json
python tests/fixtures/generate_fault_cubes.py --sweep 60 --out /tmp/sweep.json
SYNTHOSEIS_FAULT_FIXTURE=/tmp/sweep.json cargo test -p synthoseis-geo --test faults_parity -- --nocapture
# Tall cubes (default FitColumn must equal legacy): committed fixture + optional sweep
python tests/fixtures/generate_fault_cubes.py --tall            # -> tests/fixtures/fault_cubes_tall.json
python tests/fixtures/generate_fault_cubes.py --tall --tall-seeds $(seq -s, 1 40) --out /tmp/tall40.json
SYNTHOSEIS_FAULT_TALL_FIXTURE=/tmp/tall40.json cargo test -p synthoseis-geo --test faults_parity tall -- --nocapture

# Figures
cargo run --release -p synthoseis-core --example faults_demo -- /tmp/fd 4 4 96 96 128
python synthoseis-core/examples/plot_faults_demo.py /tmp/fd /tmp/faults_seed4
# Before/after vertical reach (legacy vs default FitColumn)
cargo run --release -p synthoseis-core --example faults_demo -- /tmp/r4l 4 4 96 96 128 legacy
cargo run --release -p synthoseis-core --example faults_demo -- /tmp/r4f 4 4 96 96 128 fit
python synthoseis-core/examples/plot_faults_reach.py /tmp/r4l /tmp/r4f /tmp/faults_reach_seed4.png
```
