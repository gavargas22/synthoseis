//! CLI closure minimum (closure-minimum spec §5, §6.7, §6.8):
//! `--legacy-closure-minimum`, `--min-closure-voxels N`,
//! `--legacy-closure-contact-cap`, the summary line, the root attributes,
//! forwarding to multi-process workers, and byte identity with master
//! bad1daa8 under both legacy flags.
use std::path::Path;
use std::process::{Command, Output};

/// Run on the 7e80f2af (unfolded) layered geometry: every pin of this file
/// predates the analytic folds (folds spec §7), so `--legacy-fold-geometry`
/// is added unless the run already passes it or uses a fold-free geometry.
/// [`run_folded`] runs the folded default.
fn run(args: &[&str], store: &Path) -> Output {
    let mut v: Vec<&str> = args.to_vec();
    if !args.iter().any(|a| *a == "--legacy-fold-geometry" || *a == "planar" || *a == "--legacy-toy-depth") {
        v.push("--legacy-fold-geometry");
    }
    run_folded(&v, store)
}

fn run_folded(args: &[&str], store: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_synthoseis"))
        .args(["run", "--e2e", "--chunked"])
        .args(legacy_propagation(&legacy_kinematics(args)))
        .arg("--store")
        .arg(store)
        .output()
        .expect("spawn synthoseis")
}

/// FNV-1a over every file of a store (sorted relative paths and contents),
/// ignoring the `"created"` timestamp lines of `.zattrs` / `.zmetadata`.
fn store_dir_hash(root: &Path) -> u64 {
    fn walk(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                walk(&p, out);
            } else {
                out.push(p);
            }
        }
    }
    let mut files = Vec::new();
    walk(root, &mut files);
    files.sort();
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut eat = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for f in files {
        let rel = f.strip_prefix(root).unwrap().to_string_lossy().into_owned();
        eat(rel.as_bytes());
        let bytes = std::fs::read(&f).unwrap();
        if rel.ends_with(".zattrs") || rel.ends_with(".zmetadata") {
            let text = String::from_utf8(bytes).unwrap();
            for line in text.lines().filter(|l| !l.contains("\"created\"")) {
                eat(line.as_bytes());
            }
        } else {
            eat(&bytes);
        }
    }
    h
}

fn volume_bits(p: &Path) -> Vec<u32> {
    synthoseis_io::MdioStore::open(p)
        .unwrap()
        .read_volume()
        .unwrap()
        .iter()
        .map(|x| x.to_bits())
        .collect()
}

fn zattrs(p: &Path) -> String {
    std::fs::read_to_string(p.join(".zattrs")).unwrap()
}

/// Demo cube (time mode, partial voxels, salt, 3 faults): 2 of 3
/// compartments kept at T = 20, none at 500.
const DEMO: &[&str] = &["--seed", "7", "--shape", "32,32,128", "--faults", "3"];
/// `store_dir_hash` of the `DEMO` store written by a master bad1daa8
/// binary (default flags). Reproduced with `--legacy-filter-edges` (the
/// master filter edges; filter-edge spec §6 item 4) and
/// `--legacy-salt-pv-maps` (rounded partial-voxel maps; salt pv-maps spec
/// §7).
const MASTER_BAD1DAA8_DEMO: u64 = 0x99e8_6ae5_7a12_b80c;
/// `store_dir_hash` of the `DEMO` store with the new defaults (scaled
/// minimum, contact at base + ½, physical filter edges): the regression
/// pin for the default. Was `0xa91e_7b31_5d63_fcba` (master 1c22b653,
/// before the physical filter edges moved the last 7 samples of long
/// columns and added the `filter_edges` attribute), then
/// `0x1dba_aaf9_2418_e1fe` (master a60ec34a, before the continuous salt
/// partial-voxel maps moved the stack, time labels, time `fault_labels`
/// and `salt_labels`; the closure summary is unchanged).
/// Then `0x2296_0b5b_2e8b_c16c` (master 77131867, `SCALED_DEFAULT_DEMO_7713`,
/// before the physical rock physics moved the stack and time labels;
/// reproduced with `--legacy-rock-physics`), then `0x37ea_d99d_0f5d_237f`
/// (722c59af, before the live-oil density fix: B&W eq. 24 ρ_G without a
/// second temperature correction).
/// 7e80f2af default, kept under `--legacy-fold-geometry` (folds spec §7).
const SCALED_DEFAULT_DEMO_7E80: u64 = 0x39c8_c368_beaa_b05a;
/// Folded, no unconformity (#56 head; `--legacy-unconformity`): moves
/// labels, closures and stacks against 7e80f2af.
const SCALED_DEFAULT_DEMO: u64 = 0xaa6e_6db9_448b_ee99;
/// Default (folds and the unconformity): new in the unconformity PR.
const SCALED_DEFAULT_DEMO_UNCONF: u64 = 0xbee7_163e_9285_a975;
const SCALED_DEFAULT_DEMO_7713: u64 = 0x2296_0b5b_2e8b_c16c;

/// §6.8: both legacy flags reproduce the bad1daa8 default byte for byte
/// (every array and attribute); the default differs and is pinned.
#[test]
fn legacy_closure_flags_reproduce_master_bad1daa8() {
    let dir = tempfile::tempdir().unwrap();
    let legacy = dir.path().join("legacy.mdio");
    let out = run(
        &[
            DEMO,
            &[
                "--legacy-closure-minimum",
                "--legacy-closure-contact-cap",
                "--salt-smooth-all-horizons",
                "--salt-legacy-vs",
                "--legacy-filter-edges",
                "--legacy-salt-pv-maps",
                "--legacy-rock-physics", "--legacy-fold-geometry",
            ],
        ]
        .concat(),
        &legacy,
    );
    assert!(out.status.success(), "{out:?}");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("closures: minimum 500 voxels (fixed 500, --legacy-closure-minimum), kept 0 of 3 compartments, contact cap at base cell (--legacy-closure-contact-cap)"),
        "{stdout}"
    );
    assert_eq!(
        store_dir_hash(&legacy),
        MASTER_BAD1DAA8_DEMO,
        "{:#018x}",
        store_dir_hash(&legacy)
    );
    assert!(!zattrs(&legacy).contains("closure_min"));
    let new = dir.path().join("default.mdio");
    let out = run(DEMO, &new);
    assert!(out.status.success(), "{out:?}");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("closures: minimum 20 voxels (scaled ni·nj/180, floor 20, cap 500), kept 2 of 3 compartments\n"),
        "{stdout}"
    );
    let a = zattrs(&new);
    assert!(
        a.contains("\"closure_min_voxels\": 20,")
            && a.contains("\"closure_minimum\": \"scaled-area\""),
        "{a}"
    );
    assert_ne!(volume_bits(&new), volume_bits(&legacy));
    assert_eq!(
        store_dir_hash(&new),
        SCALED_DEFAULT_DEMO_7E80,
        "{:#018x}",
        store_dir_hash(&new)
    );
    // Folded, no unconformity (#56 head 742367c8; unconformity spec §6.3,
    // isolated with `--legacy-unconformity`): 4 compartments, 1 kept
    // (7e80f2af: 3, 2 kept).
    let folded = dir.path().join("folded.mdio");
    let out = run_folded(&[DEMO, &["--legacy-unconformity"]].concat(), &folded);
    assert!(out.status.success(), "{out:?}");
    assert!(
        String::from_utf8_lossy(&out.stdout)
            .contains("closures: minimum 20 voxels (scaled ni·nj/180, floor 20, cap 500), kept 1 of 4 compartments\n"),
        "{out:?}"
    );
    assert_eq!(
        store_dir_hash(&folded),
        SCALED_DEFAULT_DEMO,
        "{:#018x}",
        store_dir_hash(&folded)
    );
    // Folded and unconformity default (bevel and ponded fill).
    let uncf = dir.path().join("unconformity.mdio");
    let out = run_folded(DEMO, &uncf);
    assert!(out.status.success(), "{out:?}");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("unconformity 1: horizon "), "{stdout}");
    assert_eq!(
        store_dir_hash(&uncf),
        SCALED_DEFAULT_DEMO_UNCONF,
        "{:#018x}",
        store_dir_hash(&uncf)
    );
    let rp = dir.path().join("legacy-rp.mdio");
    assert!(run(&[DEMO, &["--legacy-rock-physics", "--legacy-fold-geometry"]].concat(), &rp)
        .status
        .success());
    assert_eq!(
        store_dir_hash(&rp),
        SCALED_DEFAULT_DEMO_7713,
        "--legacy-rock-physics = 77131867"
    );
}

/// §6.7: `--min-closure-voxels 100` equals the library `Fixed(100)`, writes
/// no closure attributes, and reports `(fixed 100)`.
#[test]
fn min_closure_voxels_equals_library_fixed() {
    let dir = tempfile::tempdir().unwrap();
    let args = [
        "--seed",
        "102",
        "--shape",
        "24,20,128",
        "--faults",
        "4",
        "--sand-layer-fraction",
        "0.4",
        "--chunk-i",
        "5",
    ];
    let p = dir.path().join("fixed100.mdio");
    let out = run(&[&args[..], &["--min-closure-voxels", "100"]].concat(), &p);
    assert!(out.status.success(), "{out:?}");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("closures: minimum 100 voxels (fixed 100), kept 5 of 12 compartments"),
        "{stdout}"
    );
    assert!(!zattrs(&p).contains("closure_min"));
    let cfg = synthoseis_core::pipeline::E2eConfig {
        seed: 102,
        inline_count: 24,
        crossline_count: 20,
        samples: 128,
        faults: synthoseis_core::FaultConfig::legacy_with_count(4),
        rock_physics: synthoseis_core::RockPhysicsConfig {
            sand_layer_fraction: Some(0.4),
            closure_minimum: synthoseis_core::ClosureMinimum::Fixed(100),
            legacy_fold_geometry: true,
            ..Default::default()
        },
        // The CLI run above adds --legacy-propagation (NMO stretch off).
        time: synthoseis_core::TimeConfig { nmo_stretch: false, ..Default::default() },
        ..Default::default()
    };
    let lib: Vec<u32> = synthoseis_core::generate_chunked(&cfg)
        .0
        .angle_stack
        .iter()
        .map(|x| x.to_bits())
        .collect();
    assert!(
        volume_bits(&p) == lib,
        "--min-closure-voxels 100 vs library Fixed(100)"
    );
    // Fixed(400) keeps only the three largest compartments; the default
    // (T = 20) keeps five, so the stacks differ. (Fixed(100) keeps the same
    // five under lift-only, because the fifth is 138 voxels.)
    let q = dir.path().join("fixed400.mdio");
    let out = run(&[&args[..], &["--min-closure-voxels", "400"]].concat(), &q);
    assert!(out.status.success(), "{out:?}");
    assert!(String::from_utf8_lossy(&out.stdout).contains(
        "closures: minimum 400 voxels (fixed 400), kept 2 of 12 compartments"
    ));
    assert_ne!(volume_bits(&q), lib);
}

/// Closure options reach multi-process workers: the multi-process store
/// equals the single-process one for every closure flag set.
#[test]
fn closure_flags_reach_multiprocess_workers() {
    let dir = tempfile::tempdir().unwrap();
    const MP: &[&str] = &["--multiprocess", "--workers", "3"];
    const TILES: &[&str] = &["--chunk-i", "2", "--chunk-j", "4", "--chunk-k", "8"];
    for flags in [
        &[][..],
        &["--legacy-closure-minimum"][..],
        &["--min-closure-voxels", "3"][..],
        &["--legacy-closure-contact-cap"][..],
        &["--legacy-closure-minimum", "--legacy-closure-contact-cap"][..],
        &["--salt-smooth-all-horizons"][..],
        &["--salt-legacy-vs"][..],
        &[
            "--legacy-closure-minimum",
            "--legacy-closure-contact-cap",
            "--salt-smooth-all-horizons",
            "--salt-legacy-vs",
        ][..],
    ] {
        let single = dir.path().join("single.mdio");
        let out = run(&[TILES, flags].concat(), &single);
        assert!(out.status.success(), "{flags:?}: {out:?}");
        let mp = dir.path().join("mp.mdio");
        let out = run(&[MP, TILES, flags].concat(), &mp);
        assert!(out.status.success(), "{flags:?}: {out:?}");
        // Volume arrays must match. On tiny 8³ cubes the printed rms/std in
        // `.zattrs` can differ by an ULP between single-process and
        // multi-process reduction order under lift-only, so compare the
        // angle-stack bits rather than the whole store hash.
        assert_eq!(
            volume_bits(&single),
            volume_bits(&mp),
            "{flags:?}: multiprocess vs single"
        );
    }
}

/// §5: invalid combinations exit 2.
#[test]
fn invalid_closure_flags_exit_2() {
    let dir = tempfile::tempdir().unwrap();
    for (bad, msg) in [
        (
            &["--legacy-closure-minimum", "--min-closure-voxels", "50"][..],
            "mutually exclusive",
        ),
        (
            &["--min-closure-voxels", "0"][..],
            "--min-closure-voxels expects N >= 1",
        ),
        (
            &["--legacy-closure-minimum", "--no-fluids"][..],
            "have no effect with --no-fluids or --legacy-toy-depth",
        ),
        (
            &["--min-closure-voxels", "50", "--no-fluids"][..],
            "have no effect with --no-fluids",
        ),
        (
            &["--legacy-closure-contact-cap", "--no-fluids"][..],
            "have no effect with --no-fluids",
        ),
        (
            &["--legacy-closure-minimum", "--legacy-toy-depth"][..],
            "or --legacy-toy-depth",
        ),
        (
            &["--legacy-closure-contact-cap", "--legacy-whole-voxels"][..],
            "--legacy-closure-contact-cap has no effect with --legacy-whole-voxels",
        ),
        (
            &["--legacy-closure-contact-cap", "--toy-geometry", "planar"][..],
            "--legacy-closure-contact-cap has no effect",
        ),
        (
            &["--legacy-closure-contact-cap", "--closures-unsegmented"][..],
            "--closures-unsegmented or --closures-per-layer",
        ),
        (
            &["--legacy-closure-contact-cap", "--closures-per-layer"][..],
            "--closures-unsegmented or --closures-per-layer",
        ),
    ] {
        let out = run(
            &[&["--shape", "12,10,64"][..], bad].concat(),
            &dir.path().join("bad.mdio"),
        );
        assert_eq!(out.status.code(), Some(2), "{bad:?}: {out:?}");
        assert!(
            String::from_utf8_lossy(&out.stderr).contains(msg),
            "{bad:?}: {out:?}"
        );
    }
    // Accepted: the minimum flags on the planar and the legacy closure
    // modes (the rule applies there unchanged).
    for ok in [
        &["--legacy-closure-minimum", "--toy-geometry", "planar"][..],
        &["--min-closure-voxels", "5", "--closures-unsegmented"][..],
        &["--min-closure-voxels", "5", "--closures-per-layer"][..],
        &["--legacy-closure-minimum", "--legacy-whole-voxels"][..],
    ] {
        let out = run(
            &[&["--shape", "12,10,64"][..], ok].concat(),
            &dir.path().join("ok.mdio"),
        );
        assert!(out.status.success(), "{ok:?}: {out:?}");
    }
}

/// `--min-closure-voxels 500` is the legacy threshold under its own label:
/// the summary says `(fixed 500)`, not `--legacy-closure-minimum`, and the
/// store is the `--legacy-closure-minimum` store byte for byte.
#[test]
fn min_closure_voxels_500_keeps_its_label() {
    let dir = tempfile::tempdir().unwrap();
    let fixed = dir.path().join("fixed500.mdio");
    let out = run(&[DEMO, &["--min-closure-voxels", "500"]].concat(), &fixed);
    assert!(out.status.success(), "{out:?}");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("closures: minimum 500 voxels (fixed 500), kept 0 of 3 compartments\n"),
        "{stdout}"
    );
    let legacy = dir.path().join("legacy.mdio");
    let out = run(&[DEMO, &["--legacy-closure-minimum"]].concat(), &legacy);
    assert!(out.status.success(), "{out:?}");
    assert!(String::from_utf8_lossy(&out.stdout)
        .contains("closures: minimum 500 voxels (fixed 500, --legacy-closure-minimum)"));
    assert_eq!(store_dir_hash(&fixed), store_dir_hash(&legacy));
}

/// The summary's `kept K of C compartments` against the model the run
/// builds, in the two 2D-region closure modes (the segmented default is
/// covered above): K = closures kept in the elastic model's fluid maps
/// (once per sand unit for `--closures-unsegmented`, once per sand layer
/// for `--closures-per-layer`), C = the same count with a 1-voxel minimum.
#[test]
fn summary_closure_counter_matches_model_unsegmented_and_per_layer() {
    use synthoseis_core::rock_physics::{elastic_model, ElasticModel};
    use synthoseis_core::ClosureMinimum;
    fn kept(cfg: &synthoseis_core::pipeline::E2eConfig) -> usize {
        let (labels, shape) = synthoseis_core::generate_labels(cfg);
        let ElasticModel::Rpm(m) = elastic_model(cfg, &labels, shape) else {
            panic!("rock physics model expected")
        };
        let rp = &cfg.rock_physics;
        if rp.closures_per_layer {
            return m
                .layers
                .iter()
                .filter_map(|l| l.fluids.as_ref())
                .map(|f| f.closures.len())
                .sum();
        }
        // Unsegmented: every member label of a unit carries the unit's map.
        let sand = synthoseis_core::lithology::interval_sand(
            cfg.effective_lithology(),
            cfg.seed,
            m.nh,
            rp.sand_layer_fraction,
            rp.sand_layer_thickness,
        );
        synthoseis_core::lithology::closure_units(&sand)
            .iter()
            .filter_map(|&(top, end)| {
                m.layers
                    .iter()
                    .find(|l| l.interval >= top && l.interval < end && l.fluids.is_some())
                    .map(|l| l.fluids.as_ref().unwrap().closures.len())
            })
            .sum()
    }
    let dir = tempfile::tempdir().unwrap();
    for (mode, thickness, want) in [
        ("--closures-unsegmented", 1.0, (12, 21)),
        ("--closures-per-layer", 3.0, (22, 40)),
    ] {
        let t = if thickness == 1.0 { "1" } else { "3" };
        let args = [
            "--seed",
            "7",
            "--shape",
            "32,32,128",
            "--faults",
            "4",
            "--sand-layer-fraction",
            "0.5",
            "--sand-layer-thickness",
            t,
            mode,
        ];
        let out = run(&args, &dir.path().join("s.mdio"));
        assert!(out.status.success(), "{mode}: {out:?}");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let line = stdout
            .lines()
            .find(|l| l.starts_with("closures: minimum 20 voxels (scaled"))
            .unwrap_or_else(|| panic!("{mode}: {stdout}"));
        let cfg = |m: ClosureMinimum| synthoseis_core::pipeline::E2eConfig {
            seed: 7,
            inline_count: 32,
            crossline_count: 32,
            samples: 128,
            faults: synthoseis_core::FaultConfig::legacy_with_count(4),
            rock_physics: synthoseis_core::RockPhysicsConfig {
                sand_layer_fraction: Some(0.5),
                sand_layer_thickness: thickness,
                closures_unsegmented: mode == "--closures-unsegmented",
                closures_per_layer: mode == "--closures-per-layer",
                closure_minimum: m,
                legacy_fold_geometry: true,
                ..Default::default()
            },
            ..Default::default()
        };
        let (k, c) = (
            kept(&cfg(ClosureMinimum::Scaled)),
            kept(&cfg(ClosureMinimum::Fixed(1))),
        );
        assert_eq!((k, c), want, "{mode}: model counts");
        assert!(
            line.ends_with(&format!("kept {k} of {c} compartments")),
            "{mode}: summary `{line}` vs model kept {k} of {c}"
        );
    }
}

/// Every pin of this file predates fault heave (fault-kinematics spec 7a):
/// faulted runs add `--legacy-fault-kinematics` unless they pick the
/// kinematics themselves.
fn legacy_kinematics<'a>(args: &[&'a str]) -> Vec<&'a str> {
    let mut v = args.to_vec();
    let faulted = args.windows(2).any(|w| w[0] == "--faults" && w[1] != "0");
    let picks = args
        .iter()
        .any(|a| *a == "--legacy-fault-kinematics" || *a == "--fault-min-dip");
    if faulted && !picks {
        v.push("--legacy-fault-kinematics");
    }
    v
}

/// NMO stretch (roadmap item 8a) is on by default; the goldens in this file
/// predate it, so every run adds `--legacy-propagation` (master c4daca54 bit
/// for bit) unless it picks a propagation option itself.
fn legacy_propagation<'a>(args: &[&'a str]) -> Vec<&'a str> {
    let mut v = args.to_vec();
    if !args
        .iter()
        .any(|a| matches!(*a, "--legacy-propagation" | "--nmo-stretch" | "--stretch-max"))
    {
        v.push("--legacy-propagation");
    }
    v
}
