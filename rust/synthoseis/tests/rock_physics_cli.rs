//! CLI rock-physics flags: `--legacy-toy-depth` reproduces master 10f4dcd
//! stores bit for bit (single process and multi-process), the corrected
//! default differs, `--legacy-zoeppritz` reproduces master 33a3a93 stores
//! (the rock-physics default before the Zoeppritz fix), model flags reach
//! multi-process workers, and invalid combinations exit 2.
use std::path::Path;
use std::process::{Command, Output};

/// Every golden set below runs on the legacy depth-as-time axis
/// (`--legacy-depth-as-time`, depth-to-time spec §4): the pinned hashes are
/// stores written by master binaries before the time conversion, and must
/// pass unchanged. Time-mode runs use [`run_time`].
///
/// Flag-forwarding and exit-2 tests run the default (scaled) closure
/// minimum; the master goldens use [`run_master`].
fn run(args: &[&str], store: &Path) -> Output {
    run_time(&with(args, &["--legacy-depth-as-time"]), store)
}

/// [`run`] for the five master-reproduction goldens, which predate the
/// scaled closure minimum (closure-minimum spec §6.9): adds
/// `--legacy-closure-minimum` (master bad1daa8's fixed 500) unless the run
/// picks a closure minimum or has no closures. The scaled default is
/// pinned in `tests/closure_minimum_cli.rs`.
fn run_master(args: &[&str], store: &Path) -> Output {
    run(&legacy_closures(args), store)
}

fn legacy_closures<'a>(args: &[&'a str]) -> Vec<&'a str> {
    let mut v = args.to_vec();
    let picks = |a: &&str| {
        matches!(
            *a,
            "--legacy-toy-depth"
                | "--no-fluids"
                | "--min-closure-voxels"
                | "--legacy-closure-minimum"
        )
    };
    if !args.iter().any(picks) {
        v.push("--legacy-closure-minimum");
    }
    // Master goldens predate lift-only drag and Vs 2600: restore
    // ccce5cc9-era salt-on (smooth-all + Vs 2250) when the run has salt.
    // Each salt opt-out is added on its own unless the run already passes
    // it. Nothing is added when there is no salt to opt out of (those
    // flags exit 2 there): `--no-salt`, or a salt-free geometry
    // (`--legacy-toy-depth`, `--toy-geometry planar`).
    let has = |flag: &'static str| args.contains(&flag);
    let no_salt = has("--no-salt");
    let salt_free_geometry = has("--legacy-toy-depth") || has("planar");
    if !no_salt && !salt_free_geometry {
        for flag in ["--salt-smooth-all-horizons", "--salt-legacy-vs"] {
            if !has(flag) {
                v.push(flag);
            }
        }
    }
    // ... and the physical rock physics (gassmann spec §7); the toy model
    // already implies the legacy trends.
    if !has("--legacy-toy-depth") && !has("--legacy-rock-physics") {
        v.push("--legacy-rock-physics");
    }
    // ... and the analytic folds (folds spec §7): layered geometry only.
    if !salt_free_geometry && !has("--legacy-fold-geometry") {
        v.push("--legacy-fold-geometry");
    }
    v
}

/// [`run`] without the legacy axis switch: the default time output.
fn run_time(args: &[&str], store: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_synthoseis"))
        .args(["run", "--e2e", "--chunked"])
        .args(legacy_propagation(&legacy_kinematics(&whole_voxels(args))))
        .arg("--store")
        .arg(store)
        .output()
        .expect("spawn synthoseis")
}

/// Partial voxels are on by default since PR B2: the goldens here are
/// whole-voxel stores, so every layered run adds `--legacy-whole-voxels`
/// (partial-voxels spec §5.4: unchanged hashes with the opt-out). Planar,
/// `--legacy-toy-depth` and runs that pick a voxel mode are left alone.
fn whole_voxels<'a>(args: &[&'a str]) -> Vec<&'a str> {
    let mut v = args.to_vec();
    let picks = |a: &&str| {
        matches!(
            *a,
            "planar"
                | "--legacy-toy-depth"
                | "--partial-voxel-reflectivity"
                | "--legacy-whole-voxels"
        )
    };
    if !args.iter().any(picks) {
        v.push("--legacy-whole-voxels");
    }
    v
}

/// FNV-1a over the `data/fault_labels` u8 bytes.
fn fault_labels_hash(p: &Path) -> u64 {
    let v = synthoseis_io::MdioStore::open(p)
        .unwrap()
        .read_fault_labels_u8()
        .unwrap();
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in v {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// FNV-1a over the f32 bits of the stored angle stack.
fn store_hash(p: &Path) -> u64 {
    let v = synthoseis_io::MdioStore::open(p)
        .unwrap()
        .read_volume()
        .unwrap();
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for x in v {
        for b in x.to_bits().to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

const PLAIN: &[&str] = &["--shape", "12,10,64", "--chunk-i", "5"];
// `--bandpass-trailing-sample`: every RICH golden below is a store written by
// a master binary from before the bandpass trailing-sample fix.
const RICH: &[&str] = &[
    "--shape",
    "12,10,64",
    "--chunk-i",
    "5",
    "--faults",
    "3",
    "--bandpass",
    "4,30",
    "--bandpass-trailing-sample",
    "--noise-snr-db",
    "12.5",
];
const MP: &[&str] = &[
    "--multiprocess",
    "--workers",
    "3",
    "--chunk-i",
    "2",
    "--chunk-j",
    "4",
    "--chunk-k",
    "8",
];

fn with<'a>(base: &[&'a str], extra: &[&'a str]) -> Vec<&'a str> {
    base.iter().chain(extra).copied().collect()
}

// Angle-stack hashes of stores written by the master 10f4dcd binary with
// the same flags (no rock-physics flags existed there).
const MASTER_PLAIN: u64 = 0xb55a_a488_ecfe_c81d;
const MASTER_RICH: u64 = 0x8c44_6a73_c50b_5a90;
const MASTER_MP: u64 = 0x3e27_e417_f473_649f;

#[test]
fn legacy_toy_depth_flag_reproduces_master_stores() {
    let dir = tempfile::tempdir().expect("tempdir");
    for (name, base, master) in [
        ("plain", PLAIN, MASTER_PLAIN),
        ("rich", RICH, MASTER_RICH),
        ("mp", MP, MASTER_MP),
    ] {
        let legacy = dir.path().join(format!("{name}-legacy.mdio"));
        let out = run(&with(base, &["--legacy-toy-depth"]), &legacy);
        assert!(out.status.success(), "{name}: {out:?}");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains("rock physics: legacy toy depth"),
            "{stdout}"
        );
        assert_eq!(
            store_hash(&legacy),
            master,
            "{name}: legacy switch vs master"
        );

        let default = dir.path().join(format!("{name}-default.mdio"));
        let out = run(base, &default);
        assert!(out.status.success(), "{name}: {out:?}");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains("rock physics: 4 m/sample below seabed, mixing=inverse-velocity"),
            "{stdout}"
        );
        assert!(stdout.contains("zoeppritz=textbook"), "{stdout}");
        assert_ne!(
            store_hash(&default),
            master,
            "{name}: default must be the corrected model"
        );
    }
}

// Angle-stack hashes of stores written by the master 33a3a93 binary (the
// rock-physics default with the legacy Zoeppritz `det` typo).
const MASTER33_PLAIN: u64 = 0xea04_aee3_0408_fd02;
const MASTER33_RICH: u64 = 0x1210_0347_2974_e5f8;
const MASTER33_MP: u64 = 0x7e4e_878d_f8b5_3e79;
const MASTER33_MP_FLAGS: u64 = 0x6c65_d8f4_c50d_19c3;
const MODEL_FLAGS: &[&str] = &[
    "--mixing",
    "backus",
    "--net-to-gross",
    "0.7",
    "--first-random-layer",
    "0",
    "--no-fluids",
];

#[test]
fn legacy_zoeppritz_flag_reproduces_master_33a3a93_stores() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mp_flags = with(MP, MODEL_FLAGS);
    for (name, base, master) in [
        ("plain", PLAIN, MASTER33_PLAIN),
        ("rich", RICH, MASTER33_RICH),
        ("mp", MP, MASTER33_MP),
        ("mp-flags", &mp_flags[..], MASTER33_MP_FLAGS),
    ] {
        let legacy = dir.path().join(format!("{name}-lz.mdio"));
        // 33a3a93 had only the planar toy geometry.
        let out = run(
            &with(
                base,
                &[
                    "--legacy-zoeppritz",
                    "--toy-geometry",
                    "planar",
                    "--legacy-rock-physics",
                ],
            ),
            &legacy,
        );
        assert!(out.status.success(), "{name}: {out:?}");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains("zoeppritz=legacy (det typo)"), "{stdout}");
        assert_eq!(
            store_hash(&legacy),
            master,
            "{name}: --legacy-zoeppritz vs master 33a3a93"
        );
        let fixed = dir.path().join(format!("{name}-fixed.mdio"));
        assert!(run(&with(base, &["--toy-geometry", "planar"]), &fixed)
            .status
            .success());
        assert_ne!(
            store_hash(&fixed),
            master,
            "{name}: default must use the textbook Zoeppritz"
        );
    }
    // Redundant with the toy switch (which implies it): still master 10f4dcd.
    let both = dir.path().join("both.mdio");
    let out = run(
        &with(PLAIN, &["--legacy-toy-depth", "--legacy-zoeppritz"]),
        &both,
    );
    assert!(out.status.success(), "{out:?}");
    assert_eq!(store_hash(&both), MASTER_PLAIN);
}

#[test]
fn model_flags_reach_multiprocess_workers() {
    let dir = tempfile::tempdir().expect("tempdir");
    let flags = [
        "--mixing",
        "backus",
        "--net-to-gross",
        "0.7",
        "--first-random-layer",
        "0",
        "--no-fluids",
    ];
    // Multi-process children must build the same model as one process with
    // the same chunking.
    let single_args = with(&with(MP, &flags)[3..], &[]);
    let single = dir.path().join("single.mdio");
    let out = run(&single_args, &single);
    assert!(out.status.success(), "{out:?}");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains(
            "mixing=backus, net_to_gross=constant 0.7, first_random_layer=0, fluids=brine"
        ),
        "{stdout}"
    );
    let mp = dir.path().join("mp.mdio");
    let out = run(&with(MP, &flags), &mp);
    assert!(out.status.success(), "{out:?}");
    assert_eq!(store_hash(&single), store_hash(&mp));

    let default = dir.path().join("default.mdio");
    assert!(run(MP, &default).status.success());
    assert_ne!(
        store_hash(&default),
        store_hash(&mp),
        "flags must change the model"
    );
}

/// Physical parameter flags and `--legacy-rock-physics` reach multi-process
/// workers: the multi-process store equals the single-process store for
/// each setting, and the settings differ from each other.
#[test]
fn rock_physics_flags_reach_multiprocess_workers() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut hashes = Vec::new();
    for (name, flags) in [
        ("physical", &[][..]),
        ("legacy", &["--legacy-rock-physics"][..]),
        (
            "params",
            &[
                "--gas-saturation",
                "0.3",
                "--brine-salinity",
                "0.08",
                "--sand-athy-c",
                "0.35",
                "--dry-frame",
                "critical-porosity",
            ][..],
        ),
    ] {
        let mp = dir.path().join(format!("{name}-mp.mdio"));
        let out = run(&with(MP, flags), &mp);
        assert!(out.status.success(), "{name}: {out:?}");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let line = if name == "legacy" {
            "rock physics: legacy trends"
        } else {
            "rock physics: physical (Athy"
        };
        assert!(stdout.contains(line), "{name}: {stdout}");
        let one = dir.path().join(format!("{name}-one.mdio"));
        let single: Vec<&str> = with(&MP[3..], flags);
        assert!(run(&single, &one).status.success(), "{name}");
        assert_eq!(
            store_hash(&mp),
            store_hash(&one),
            "{name}: multi-process vs single process"
        );
        hashes.push(store_hash(&mp));
    }
    assert_ne!(hashes[0], hashes[1]);
    assert_ne!(hashes[0], hashes[2]);
}

#[test]
fn invalid_rock_physics_flags_exit_2() {
    let dir = tempfile::tempdir().expect("tempdir");
    for (bad, msg) in [
        (
            ["--legacy-toy-depth", "--mixing", "backus"].as_slice(),
            "no effect with --legacy-toy-depth",
        ),
        (
            &["--legacy-toy-depth", "--no-fluids"],
            "no effect with --legacy-toy-depth",
        ),
        (
            &["--mixing", "wyllie"],
            "--mixing expects inverse-velocity or backus",
        ),
        (&["--net-to-gross", "1.5"], "net"),
        // Physical rock physics (gassmann spec §5, §6).
        (
            &["--legacy-rock-physics", "--sand-phi0", "0.45"],
            "no effect with --legacy-rock-physics",
        ),
        (
            &["--legacy-rock-physics", "--gas-saturation", "0.5"],
            "no effect with --legacy-rock-physics",
        ),
        (
            &["--legacy-rock-physics", "--dry-frame", "soft-sand"],
            "no effect with --legacy-rock-physics",
        ),
        (
            &["--legacy-rock-physics", "--compaction-form", "depth"],
            "no effect with --legacy-rock-physics",
        ),
        (
            &["--legacy-toy-depth", "--brine-salinity", "0.05"],
            "no effect with --legacy-toy-depth",
        ),
        (
            &["--legacy-toy-depth", "--legacy-rock-physics"],
            "implied by --legacy-toy-depth",
        ),
        (&["--brine-salinity", "0.5"], "--brine-salinity must be in"),
        (&["--sand-phi0", "0.9"], "--sand-phi0 must be in"),
        (&["--dry-frame", "stiff"], "--dry-frame must be"),
        (
            &["--compaction-form", "porosity"],
            "--compaction-form must be",
        ),
        (
            &["--athy-sigma0", "50"],
            "--athy-sigma0 needs --compaction-form stress",
        ),
    ] {
        let out = run(&with(PLAIN, bad), &dir.path().join("bad.mdio"));
        assert_eq!(out.status.code(), Some(2), "{bad:?}: {out:?}");
        assert!(
            String::from_utf8_lossy(&out.stderr).contains(msg),
            "{bad:?}: {out:?}"
        );
    }
}

/// `--toy-geometry`: layered is the default, both geometries reach
/// multi-process workers (bit-identical to one process), and they differ.
#[test]
fn toy_geometry_flag_reaches_workers() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut hashes = Vec::new();
    for geometry in [None, Some("layered"), Some("planar")] {
        let extra: Vec<&str> = geometry
            .map(|g| vec!["--toy-geometry", g])
            .unwrap_or_default();
        let name = geometry.unwrap_or("default");
        let single = dir.path().join(format!("{name}-single.mdio"));
        let out = run(&with(&MP[3..], &extra), &single);
        assert!(out.status.success(), "{name}: {out:?}");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let want = format!("toy geometry: {}", geometry.unwrap_or("layered"));
        assert!(stdout.contains(&want), "{name}: {stdout}");
        let mp = dir.path().join(format!("{name}-mp.mdio"));
        let out = run(&with(MP, &extra), &mp);
        assert!(out.status.success(), "{name}: {out:?}");
        assert_eq!(
            store_hash(&single),
            store_hash(&mp),
            "{name}: multiprocess vs single"
        );
        hashes.push(store_hash(&single));
    }
    assert_eq!(hashes[0], hashes[1], "default is layered");
    assert_ne!(hashes[1], hashes[2], "layered vs planar");
}

#[test]
fn invalid_toy_geometry_flags_exit_2() {
    let dir = tempfile::tempdir().expect("tempdir");
    for (bad, msg) in [
        (
            ["--legacy-toy-depth", "--toy-geometry", "layered"].as_slice(),
            "no effect with --legacy-toy-depth",
        ),
        (&["--toy-geometry", "salt"], "--toy-geometry"),
    ] {
        let out = run(&with(PLAIN, bad), &dir.path().join("bad.mdio"));
        assert_eq!(out.status.code(), Some(2), "{bad:?}: {out:?}");
        assert!(
            String::from_utf8_lossy(&out.stderr).contains(msg),
            "{bad:?}: {out:?}"
        );
    }
    // Explicit planar with the toy switch is redundant but accepted.
    let ok = dir.path().join("ok.mdio");
    let out = run(
        &with(PLAIN, &["--legacy-toy-depth", "--toy-geometry", "planar"]),
        &ok,
    );
    assert!(out.status.success(), "{out:?}");
    assert_eq!(store_hash(&ok), MASTER_PLAIN);
}

// Angle-stack hashes of stores written by the master binary after #30
// (layered geometry, alternating lithology) with the same flags.
const MASTER30_PLAIN: u64 = 0x1c8a_d8b3_5687_42d6;
const MASTER30_RICH: u64 = 0x55d8_6de1_924e_e347;
const MASTER30_MP: u64 = 0xbdd5_2772_230c_2542;
const MASTER30_DEEP: u64 = 0xb891_542c_7783_2264;
const DEEP: &[&str] = &["--shape", "24,20,160", "--faults", "3", "--chunk-i", "5"];

/// `--toy-lithology alternating` reproduces master after #30 bit for bit;
/// the Markov default differs.
#[test]
fn alternating_lithology_reproduces_master_after_30() {
    let dir = tempfile::tempdir().expect("tempdir");
    for (name, base, master) in [
        ("plain", PLAIN, MASTER30_PLAIN),
        ("rich", RICH, MASTER30_RICH),
        ("mp", MP, MASTER30_MP),
        ("deep", DEEP, MASTER30_DEEP),
    ] {
        let alt = dir.path().join(format!("{name}-alt.mdio"));
        let out = run_master(
            &with(base, &["--toy-lithology", "alternating", "--no-salt"]),
            &alt,
        );
        assert!(out.status.success(), "{name}: {out:?}");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains("toy lithology: alternating"),
            "{name}: {stdout}"
        );
        assert_eq!(
            store_hash(&alt),
            master,
            "{name}: --toy-lithology alternating vs master after #30"
        );
    }
    let markov = dir.path().join("deep-markov.mdio");
    let out = run_master(DEEP, &markov);
    assert!(out.status.success(), "{out:?}");
    assert!(String::from_utf8_lossy(&out.stdout).contains("toy lithology: markov (sand fraction"));
    assert_ne!(
        store_hash(&markov),
        MASTER30_DEEP,
        "default must use the Markov lithology"
    );
}

/// Lithology and salt options reach multi-process workers (real worker
/// processes; workers exit 2 on a flag they reject). The 8³ multi-process
/// cube has no salt voxels, so the salt switches cannot change its output
/// here; `main.rs::tests::salt_flags_reach_multiprocess_workers` checks the
/// salt flags on a salt-bearing cube.
#[test]
fn lithology_flags_reach_multiprocess_workers() {
    let dir = tempfile::tempdir().expect("tempdir");
    for flags in [
        &[][..],
        &[
            "--sand-layer-fraction",
            "0.5",
            "--sand-layer-thickness",
            "1",
        ][..],
        &["--toy-lithology", "alternating"][..],
        &["--toy-geometry", "planar"][..],
        &["--closures-per-layer"][..],
        &["--closures-unsegmented"][..],
        &["--no-salt"][..],
        &["--salt-legacy-top-offset"][..],
        &["--salt-smooth-all-horizons"][..],
        &["--salt-legacy-vs"][..],
        // `run` adds --legacy-whole-voxels unless the run picks a voxel
        // mode, and --legacy-salt-pv-maps needs partial voxels.
        &[
            "--legacy-salt-pv-maps",
            "--partial-voxel-reflectivity",
            "cell",
        ][..],
    ] {
        let single = dir.path().join("single.mdio");
        let out = run(&with(&MP[3..], flags), &single);
        assert!(out.status.success(), "{flags:?}: {out:?}");
        let mp = dir.path().join("mp.mdio");
        let out = run(&with(MP, flags), &mp);
        assert!(out.status.success(), "{flags:?}: {out:?}");
        assert_eq!(
            store_hash(&single),
            store_hash(&mp),
            "{flags:?}: multiprocess vs single"
        );
    }
}

#[test]
fn invalid_lithology_flags_exit_2() {
    let dir = tempfile::tempdir().expect("tempdir");
    for (bad, msg) in [
        (["--toy-geometry", "planar", "--toy-lithology", "markov"].as_slice(), "planar geometry"),
        (&["--legacy-toy-depth", "--sand-layer-fraction", "0.2"], "planar geometry"),
        (&["--toy-lithology", "alternating", "--sand-layer-thickness", "3"], "no effect with --toy-lithology alternating"),
        (&["--sand-layer-fraction", "0.7"], "unreachable"),
        (&["--sand-layer-thickness", "0.5"], "--sand-layer-thickness must be >= 1"),
        (&["--toy-lithology", "fluvial"], "--toy-lithology expects markov or alternating"),
        (&["--closures-per-layer", "--legacy-toy-depth"], "--closures-per-layer has no effect with --legacy-toy-depth"),
        (&["--closures-per-layer", "--no-fluids"], "--closures-per-layer has no effect with --legacy-toy-depth or --no-fluids"),
        (&["--closures-per-layer", "--toy-geometry", "planar"], "--closures-per-layer has no effect with the planar geometry"),
        (&["--closures-unsegmented", "--legacy-toy-depth"], "--closures-unsegmented has no effect with --legacy-toy-depth"),
        (&["--closures-unsegmented", "--no-fluids"], "--closures-unsegmented has no effect with --legacy-toy-depth, --no-fluids"),
        (&["--closures-unsegmented", "--closures-per-layer"], "--closures-unsegmented has no effect with --legacy-toy-depth, --no-fluids or --closures-per-layer"),
        (&["--closures-unsegmented", "--toy-geometry", "planar"], "--closures-unsegmented has no effect with the planar geometry"),
        (&["--no-salt", "--toy-geometry", "planar"], "--no-salt / --salt-legacy-top-offset / --salt-smooth-all-horizons / --salt-legacy-vs / --legacy-salt-pv-maps have no effect with the planar geometry"),
        (&["--no-salt", "--legacy-toy-depth"], "--no-salt / --salt-legacy-top-offset / --salt-smooth-all-horizons / --salt-legacy-vs / --legacy-salt-pv-maps have no effect with the planar geometry or --legacy-toy-depth"),
        (&["--salt-legacy-top-offset", "--toy-geometry", "planar"], "have no effect with the planar geometry"),
        (&["--salt-legacy-top-offset", "--no-salt"], "--salt-legacy-top-offset has no effect with --no-salt"),
        (&["--salt-smooth-all-horizons", "--no-salt"], "--salt-smooth-all-horizons has no effect with --no-salt"),
        (&["--salt-smooth-all-horizons", "--toy-geometry", "planar"], "have no effect with the planar geometry"),
        (&["--salt-smooth-all-horizons", "--legacy-toy-depth"], "have no effect with the planar geometry or --legacy-toy-depth"),
        (&["--salt-legacy-vs", "--no-salt"], "--salt-legacy-vs has no effect with --no-salt"),
        (&["--salt-legacy-vs", "--toy-geometry", "planar"], "have no effect with the planar geometry"),
        (&["--salt-legacy-vs", "--legacy-toy-depth"], "have no effect with the planar geometry or --legacy-toy-depth"),
        (&["--legacy-salt-pv-maps", "--no-salt"], "--legacy-salt-pv-maps has no effect with --no-salt"),
        (&["--legacy-salt-pv-maps", "--toy-geometry", "planar"], "--legacy-salt-pv-maps have no effect with the planar geometry"),
        (&["--legacy-salt-pv-maps", "--legacy-toy-depth"], "have no effect with the planar geometry or --legacy-toy-depth"),
        (&["--legacy-salt-pv-maps", "--legacy-whole-voxels"], "--legacy-salt-pv-maps has no effect with --legacy-whole-voxels (no partial-voxel maps)"),
        (&["--fault-labels-through-salt", "--faults", "2", "--toy-geometry", "planar"], "--fault-labels-through-salt has no effect with the planar geometry"),
        (&["--fault-labels-through-salt", "--faults", "2", "--legacy-toy-depth"], "--fault-labels-through-salt has no effect with the planar geometry or --legacy-toy-depth"),
        (&["--fault-labels-through-salt", "--faults", "2", "--no-salt"], "--fault-labels-through-salt has no effect with --no-salt"),
        (&["--fault-labels-through-salt"], "--fault-labels-through-salt has no effect without --faults"),
        (&["--fault-labels-through-salt", "--faults", "0"], "--fault-labels-through-salt has no effect without --faults"),
    ] {
        let out = run(&with(PLAIN, bad), &dir.path().join("bad.mdio"));
        assert_eq!(out.status.code(), Some(2), "{bad:?}: {out:?}");
        assert!(String::from_utf8_lossy(&out.stderr).contains(msg), "{bad:?}: {out:?}");
    }
}

// Angle-stack hashes of stores written by the master 8b5988f binary
// (closures on every sand layer) with the same flags.
const MASTER8B_PLAIN: u64 = 0x2205_9836_d641_6f98;
const MASTER8B_RICH: u64 = 0x204c_83fa_48a4_befb;
const MASTER8B_MP: u64 = 0x2841_1c79_845b_b9a5;
const MASTER8B_DEEP: u64 = 0xd1a3_74bf_b795_15e5;
const MASTER8B_SAND: u64 = 0xcd58_f19d_3cf8_f60a;
/// Two multi-layer sand units close on the dome at this size.
const SAND: &[&str] = &[
    "--shape",
    "32,32,128",
    "--chunk-i",
    "16",
    "--sand-layer-fraction",
    "0.5",
    "--sand-layer-thickness",
    "3",
];
/// `SAND` with closures per sand unit (the default).
const SAND_UNIT: u64 = 0xee90_356c_257c_d617;

/// `--closures-per-layer` reproduces master 8b5988f bit for bit; the
/// per-unit default differs once a multi-layer sand unit closes.
#[test]
fn closures_per_layer_flag_reproduces_master_8b5988f() {
    let dir = tempfile::tempdir().expect("tempdir");
    for (name, base, master) in [
        ("plain", PLAIN, MASTER8B_PLAIN),
        ("rich", RICH, MASTER8B_RICH),
        ("mp", MP, MASTER8B_MP),
        ("deep", DEEP, MASTER8B_DEEP),
        ("sand", SAND, MASTER8B_SAND),
    ] {
        let pl = dir.path().join(format!("{name}-pl.mdio"));
        let out = run_master(&with(base, &["--closures-per-layer", "--no-salt"]), &pl);
        assert!(out.status.success(), "{name}: {out:?}");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains("closures: per sand layer (--closures-per-layer"),
            "{name}: {stdout}"
        );
        assert_eq!(
            store_hash(&pl),
            master,
            "{name}: --closures-per-layer vs master 8b5988f"
        );
    }
    let unit = dir.path().join("sand-unit.mdio");
    let out = run_master(&with(SAND, &["--no-salt"]), &unit);
    assert!(out.status.success(), "{out:?}");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("closures: per sand unit (3 units with closures, 2 multi-layer)"),
        "{stdout}"
    );
    assert_eq!(store_hash(&unit), SAND_UNIT);
    assert_ne!(SAND_UNIT, MASTER8B_SAND);
}

// Angle-stack hashes of stores written by the master ef2dc42 binary
// (closures per sand unit, unsegmented) with the same flags. PLAIN, RICH,
// MP and DEEP have no multi-layer closing unit there, so they equal the
// 8b5988f hashes; SAND is `SAND_UNIT`.
const MASTEREF_FAULTED_7: u64 = 0x7d71_8e21_c6a7_aaab;
const MASTEREF_FAULTED_4: u64 = 0xac94_e179_5801_bd3d;
/// Sandy, thin sand units, 4 faults: fault juxtaposition joins closures of
/// different units into one compartment.
const FAULTED: &[&str] = &[
    "--shape",
    "32,32,128",
    "--chunk-i",
    "16",
    "--faults",
    "4",
    "--sand-layer-fraction",
    "0.5",
    "--sand-layer-thickness",
    "1",
];
/// `FAULTED` with 3D segmentation (the default).
const SEGMENTED_FAULTED_7: u64 = 0xd928_4752_66cc_e43e;
const SEGMENTED_FAULTED_4: u64 = 0xf41a_4e80_cb38_7735;

/// `--closures-unsegmented` reproduces master ef2dc42 bit for bit; the
/// segmented default differs once a fault splits or joins closures, and
/// equals ef2dc42 when it does not.
#[test]
fn closures_unsegmented_flag_reproduces_master_ef2dc42() {
    let dir = tempfile::tempdir().expect("tempdir");
    for (name, base, master, segmented_same) in [
        ("plain", PLAIN, MASTER8B_PLAIN, true),
        ("rich", RICH, MASTER8B_RICH, true),
        ("mp", MP, MASTER8B_MP, true),
        ("deep", DEEP, MASTER8B_DEEP, true),
        ("sand", SAND, SAND_UNIT, true),
        (
            "faulted7",
            &with(FAULTED, &["--seed", "7"])[..],
            MASTEREF_FAULTED_7,
            false,
        ),
        (
            "faulted4",
            &with(FAULTED, &["--seed", "4"])[..],
            MASTEREF_FAULTED_4,
            false,
        ),
    ] {
        let un = dir.path().join(format!("{name}-un.mdio"));
        let out = run_master(&with(base, &["--closures-unsegmented", "--no-salt"]), &un);
        assert!(out.status.success(), "{name}: {out:?}");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains("unsegmented (--closures-unsegmented, master ef2dc42)"),
            "{name}: {stdout}"
        );
        assert_eq!(
            store_hash(&un),
            master,
            "{name}: --closures-unsegmented vs master ef2dc42"
        );
        let seg = dir.path().join(format!("{name}-seg.mdio"));
        let out = run_master(&with(base, &["--no-salt"]), &seg);
        assert!(out.status.success(), "{name}: {out:?}");
        assert!(String::from_utf8_lossy(&out.stdout).contains("3D-segmented across faults"));
        assert_eq!(
            store_hash(&seg) == master,
            segmented_same,
            "{name}: segmented vs ef2dc42"
        );
    }
    for (seed, want) in [("7", SEGMENTED_FAULTED_7), ("4", SEGMENTED_FAULTED_4)] {
        let p = dir.path().join(format!("seg{seed}.mdio"));
        assert!(
            run_master(&with(FAULTED, &["--seed", seed, "--no-salt"]), &p)
                .status
                .success()
        );
        assert_eq!(store_hash(&p), want, "segmented faulted seed {seed}");
        // Tiling does not change the segmented output.
        let q = dir.path().join(format!("seg{seed}-tiles.mdio"));
        let tiled = with(
            &FAULTED[4..],
            &[
                "--shape",
                "32,32,128",
                "--chunk-i",
                "3",
                "--chunk-j",
                "7",
                "--chunk-k",
                "16",
                "--seed",
                seed,
                "--no-salt",
            ],
        );
        assert!(run_master(&tiled, &q).status.success());
        assert_eq!(store_hash(&q), want, "segmented faulted seed {seed}, tiles");
    }
}

// Angle-stack hashes of stores written by the master b4f4259 binary (no
// salt) with the same flags; `--no-salt` stores are byte-identical there.
const MASTERB4_PLAIN: u64 = 0x2205_9836_d641_6f98;
const MASTERB4_RICH: u64 = 0x204c_83fa_48a4_befb;
const MASTERB4_MP: u64 = 0x2841_1c79_845b_b9a5;
const MASTERB4_DEEP: u64 = 0xd1a3_74bf_b795_15e5;
const MASTERB4_SAND: u64 = 0xee90_356c_257c_d617;
const MASTERB4_FAULTED_7: u64 = 0xd928_4752_66cc_e43e;
// The same runs with the default salt body (this branch).
const SALT_PLAIN: u64 = 0x90e7_47af_ef37_a8e5;
const SALT_RICH: u64 = 0xc64a_edda_ee03_ff02;
const SALT_MP: u64 = 0x5f5f_85af_e374_3e75;
const SALT_DEEP: u64 = 0x3144_ba5f_39b5_5ee1;
const SALT_SAND: u64 = 0x5d8a_0071_9fa0_731d;
const SALT_FAULTED_7: u64 = 0x3980_7024_06ef_ee2a;

/// `--no-salt` reproduces master b4f4259 bit for bit (no `salt_labels`
/// array); the default adds the salt body, writes `data/salt_labels` equal
/// to the library salt body, and changes the output.
#[test]
fn no_salt_flag_reproduces_master_b4f4259() {
    let dir = tempfile::tempdir().expect("tempdir");
    let faulted7 = with(FAULTED, &["--seed", "7"]);
    for (name, base, master, salted, voxels) in [
        ("plain", PLAIN, MASTERB4_PLAIN, SALT_PLAIN, 212),
        ("rich", RICH, MASTERB4_RICH, SALT_RICH, 212),
        ("mp", MP, MASTERB4_MP, SALT_MP, 0),
        ("deep", DEEP, MASTERB4_DEEP, SALT_DEEP, 2996),
        ("sand", SAND, MASTERB4_SAND, SALT_SAND, 4083),
        (
            "faulted7",
            &faulted7[..],
            MASTERB4_FAULTED_7,
            SALT_FAULTED_7,
            2336,
        ),
    ] {
        let off = dir.path().join(format!("{name}-off.mdio"));
        let out = run_master(&with(base, &["--no-salt"]), &off);
        assert!(out.status.success(), "{name}: {out:?}");
        assert!(
            String::from_utf8_lossy(&out.stdout).contains("salt: off (--no-salt, master b4f4259)")
        );
        assert_eq!(
            store_hash(&off),
            master,
            "{name}: --no-salt vs master b4f4259"
        );
        assert!(
            !off.join("data").join("salt_labels").exists(),
            "{name}: no salt_labels without salt"
        );
        let on = dir.path().join(format!("{name}-on.mdio"));
        let out = run_master(base, &on);
        assert!(out.status.success(), "{name}: {out:?}");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains(&format!("{voxels} voxels in")),
            "{name}: {stdout}"
        );
        assert_eq!(store_hash(&on), salted, "{name}: salt default");
        assert_ne!(salted, master);
        let mask = synthoseis_io::MdioStore::open(&on)
            .unwrap()
            .read_salt_labels_u8()
            .unwrap();
        assert_eq!(
            mask.iter().map(|&v| v as usize).sum::<usize>(),
            voxels,
            "{name}: salt_labels"
        );
    }
}

// `data/fault_labels` hashes (`fault_labels_hash`). RICH runs without
// `--bandpass-trailing-sample` on b4f4259 (fault labels do not depend on it).
// * b4f4259 binary (no salt):
const MASTERB4_FAULTLABELS_RICH: u64 = 0x308e_493b_ecf1_8a69;
const MASTERB4_FAULTLABELS_FAULTED_7: u64 = 0xa9e3_75f6_0583_105a;
const MASTERB4_FAULTLABELS_FAULTED_4: u64 = 0x49af_e59b_ac75_27a9;
// * master 2b3850ba binary (#34 salt, fault labels through the salt):
const SALT34_FAULTLABELS_RICH: u64 = 0x308e_493b_ecf1_8a69;
const SALT34_FAULTLABELS_FAULTED_7: u64 = 0xa9e3_75f6_0583_105a;
const SALT34_FAULTLABELS_FAULTED_4: u64 = 0x6f3c_1595_e1c7_cc9e;
// * this default (fault AND NOT salt). RICH: no fault voxel in the salt.
const SALTMASK_FAULTLABELS_RICH: u64 = 0x308e_493b_ecf1_8a69;
const SALTMASK_FAULTLABELS_FAULTED_7: u64 = 0x040c_4656_e7d7_a3a9;
const SALTMASK_FAULTLABELS_FAULTED_4: u64 = 0x637e_543d_457a_8b56;
/// Angle-stack hash of `FAULTED --seed 4` with salt (master 2b3850ba).
const SALT_FAULTED_4: u64 = 0x344b_1c52_2ed3_0a7a;

/// Fault labels are `fault AND NOT salt` by default; the angle stack is
/// unchanged (label-only). `--fault-labels-through-salt` reproduces master
/// 2b3850ba (fault labels and angle stack), and `--no-salt` keeps the
/// b4f4259 fault labels.
#[test]
fn fault_labels_through_salt_flag_reproduces_master_2b3850ba() {
    let dir = tempfile::tempdir().expect("tempdir");
    let faulted7 = with(FAULTED, &["--seed", "7"]);
    let faulted4 = with(FAULTED, &["--seed", "4"]);
    for (name, base, angles, b4, salt34, masked, in_salt) in [
        (
            "rich",
            RICH,
            SALT_RICH,
            MASTERB4_FAULTLABELS_RICH,
            SALT34_FAULTLABELS_RICH,
            SALTMASK_FAULTLABELS_RICH,
            0,
        ),
        (
            "faulted7",
            &faulted7[..],
            SALT_FAULTED_7,
            MASTERB4_FAULTLABELS_FAULTED_7,
            SALT34_FAULTLABELS_FAULTED_7,
            SALTMASK_FAULTLABELS_FAULTED_7,
            423,
        ),
        (
            "faulted4",
            &faulted4[..],
            SALT_FAULTED_4,
            MASTERB4_FAULTLABELS_FAULTED_4,
            SALT34_FAULTLABELS_FAULTED_4,
            SALTMASK_FAULTLABELS_FAULTED_4,
            710,
        ),
    ] {
        let p = dir.path().join(format!("{name}-default.mdio"));
        let out = run_master(base, &p);
        assert!(out.status.success(), "{name}: {out:?}");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains(&format!("masked_in_salt={in_salt} ")),
            "{name}: {stdout}"
        );
        assert_eq!(fault_labels_hash(&p), masked, "{name}: masked default");
        assert_eq!(
            store_hash(&p),
            angles,
            "{name}: angle stack unchanged by the mask"
        );
        let store = synthoseis_io::MdioStore::open(&p).unwrap();
        let f = store.read_fault_labels_u8().unwrap();
        let s = store.read_salt_labels_u8().unwrap();
        assert!(
            f.iter().zip(&s).all(|(a, b)| a & b == 0),
            "{name}: fault and salt"
        );

        let p = dir.path().join(format!("{name}-through.mdio"));
        let out = run_master(&with(base, &["--fault-labels-through-salt"]), &p);
        assert!(out.status.success(), "{name}: {out:?}");
        assert!(String::from_utf8_lossy(&out.stdout).contains("(--fault-labels-through-salt)"));
        assert_eq!(
            fault_labels_hash(&p),
            salt34,
            "{name}: --fault-labels-through-salt vs master 2b3850ba"
        );
        assert_eq!(
            store_hash(&p),
            angles,
            "{name}: --fault-labels-through-salt angle stack"
        );
        assert_eq!(masked == salt34, in_salt == 0, "{name}");

        let p = dir.path().join(format!("{name}-off.mdio"));
        assert!(run_master(&with(base, &["--no-salt"]), &p).status.success());
        assert_eq!(
            fault_labels_hash(&p),
            b4,
            "{name}: --no-salt fault labels vs master b4f4259"
        );
    }
}

/// `--salt-smooth-all-horizons` restores master ccce5cc9 salt-on angle
/// stacks on the demo cube; the default (lift-only) differs and prints
/// `drag: lift-only`.
#[test]
fn salt_smooth_all_horizons_reproduces_ccce5cc9_demo() {
    let dir = tempfile::tempdir().unwrap();
    const DEMO: &[&str] = &["--seed", "7", "--shape", "32,32,128", "--faults", "3"];
    /// Angle-stack hash of DEMO under ccce5cc9 defaults (= smooth-all),
    /// with ccce5cc9's filter edges (`--legacy-filter-edges`).
    const CCCE5CC9_DEMO: u64 = 0xe43f_d5c4_e35d_71c0;
    let smooth = dir.path().join("smooth.mdio");
    let out = run_time(
        &with(
            DEMO,
            &[
                "--salt-smooth-all-horizons",
                "--salt-legacy-vs",
                "--legacy-filter-edges",
                "--legacy-rock-physics", "--legacy-fold-geometry",
            ],
        ),
        &smooth,
    );
    assert!(out.status.success(), "{out:?}");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("drag: smooth-all (--salt-smooth-all-horizons)"),
        "{stdout}"
    );
    assert_eq!(
        store_hash(&smooth),
        CCCE5CC9_DEMO,
        "{:#018x}",
        store_hash(&smooth)
    );
    let lift = dir.path().join("lift.mdio");
    let out = run_time(&with(DEMO, &["--legacy-filter-edges"]), &lift);
    assert!(out.status.success(), "{out:?}");
    assert!(String::from_utf8_lossy(&out.stdout).contains("drag: lift-only"));
    assert_ne!(store_hash(&lift), store_hash(&smooth));
}

/// `--salt-legacy-vs` restores master f15b87ac salt-on angle stacks on the
/// demo cube (lift-only drag, Vs 2250); the default (Vs 2600) differs and
/// prints `salt properties: ... Vs 2600`.
#[test]
fn salt_legacy_vs_reproduces_f15b87ac_demo() {
    let dir = tempfile::tempdir().unwrap();
    const DEMO: &[&str] = &["--seed", "7", "--shape", "32,32,128", "--faults", "3"];
    /// Angle-stack hash of DEMO under f15b87ac defaults (= lift-only, Vs
    /// 2250), with f15b87ac's filter edges (`--legacy-filter-edges`).
    const F15B87AC_DEMO: u64 = 0x2a86_81eb_4b10_7b1d;
    let legacy = dir.path().join("legacy.mdio");
    let out = run_time(
        &with(
            DEMO,
            &[
                "--salt-legacy-vs",
                "--legacy-filter-edges",
                "--legacy-rock-physics", "--legacy-fold-geometry",
            ],
        ),
        &legacy,
    );
    assert!(out.status.success(), "{out:?}");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("salt properties: rho 2.17, Vp 4500, Vs 2250 (--salt-legacy-vs)"),
        "{stdout}"
    );
    assert!(stdout.contains("drag: lift-only"), "{stdout}");
    assert_eq!(
        store_hash(&legacy),
        F15B87AC_DEMO,
        "{:#018x}",
        store_hash(&legacy)
    );
    let neu = dir.path().join("new.mdio");
    let out = run_time(&with(DEMO, &["--legacy-filter-edges"]), &neu);
    assert!(out.status.success(), "{out:?}");
    assert!(String::from_utf8_lossy(&out.stdout)
        .contains("salt properties: rho 2.17, Vp 4500, Vs 2600"));
    assert_ne!(store_hash(&neu), store_hash(&legacy));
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
