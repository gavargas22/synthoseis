//! Worker-mode, partition-plan write, and multiprocess orchestrator CLI paths.
use std::path::PathBuf;
use std::process::Command;

use synthoseis_core::{
    finalize_multiprocess_e2e, multiprocess_plan_path, prepare_multiprocess_store,
    run_worker_partition, JobPartitionPlan, RunConfig,
};

/// Returns true if worker mode ran (caller should return).
pub fn maybe_run_worker(
    worker_id: Option<usize>,
    e2e: bool,
    chunked: bool,
    store: &Option<PathBuf>,
    partition_plan: &Option<PathBuf>,
    seed: u64,
    inline_count: usize,
    crossline_count: usize,
    samples: usize,
    chunk_shape: Option<[usize; 3]>,
    rock: &synthoseis_core::RockPhysicsConfig,
    geometry: synthoseis_core::ToyGeometry,
    time: &synthoseis_core::TimeConfig,
) -> bool {
    let Some(wid) = worker_id else {
        return false;
    };
    if !(e2e && chunked) {
        eprintln!("--worker-id requires --e2e --chunked");
        std::process::exit(2);
    }
    let store_path = store.clone().unwrap_or_else(|| {
        eprintln!("--worker-id requires --store");
        std::process::exit(2);
    });
    let plan_path = partition_plan.clone().unwrap_or_else(|| {
        eprintln!("--worker-id requires --partition-plan");
        std::process::exit(2);
    });
    let json = std::fs::read_to_string(&plan_path).unwrap_or_else(|e| {
        eprintln!("read partition plan {}: {e}", plan_path.display());
        std::process::exit(1);
    });
    let plan = JobPartitionPlan::from_json(&json).unwrap_or_else(|e| {
        eprintln!("parse partition plan: {e}");
        std::process::exit(1);
    });
    let cfg = synthoseis_core::pipeline::E2eConfig { maps_cache: Default::default(),
        time: time.clone(),
        faults: Default::default(),
        filters: Default::default(),
        seed,
        inline_count,
        crossline_count,
        samples,
        store_path: Some(store_path.clone()),
        chunk_shape: chunk_shape.or_else(|| {
            Some(synthoseis_core::pipeline_stream::resolve_chunk_shape(
                &synthoseis_core::pipeline::E2eConfig { maps_cache: Default::default(),
                    time: time.clone(),
                    faults: Default::default(),
                    filters: Default::default(),
                    seed,
                    inline_count,
                    crossline_count,
                    samples,
                    store_path: None,
                    chunk_shape: None,
                    rock_physics: rock.clone(),
                    geometry: Default::default(),
                },
            ))
        }),
        rock_physics: rock.clone(),
        geometry,
    };
    let stats = run_worker_partition(&cfg, &plan, wid, &store_path).unwrap_or_else(|e| {
        eprintln!("worker {wid} failed: {e}");
        std::process::exit(1);
    });
    println!(
        "worker {wid} complete: tiles={}, peak_temp_bytes={}, store={}",
        stats.tiles_processed,
        stats.peak_temp_bytes,
        store_path.display()
    );
    true
}

pub fn maybe_write_partition_plan(
    partition_plan: &Option<PathBuf>,
    multiprocess: bool,
    chunked: bool,
    chunk_i: Option<usize>,
    config: &RunConfig,
    workers: usize,
    seed: u64,
    inline_count: usize,
    crossline_count: usize,
    samples: usize,
    chunk_shape: Option<[usize; 3]>,
    time: &synthoseis_core::TimeConfig,
) {
    let rock = synthoseis_core::RockPhysicsConfig::default();
    let Some(ref plan_path) = partition_plan else {
        return;
    };
    if multiprocess {
        return;
    }
    let plan = if chunked || chunk_i.is_some() {
        let ci = chunk_shape.map(|c| c[0]).unwrap_or_else(|| {
            synthoseis_core::pipeline_stream::resolve_chunk_shape(
                &synthoseis_core::pipeline::E2eConfig { maps_cache: Default::default(),
                    time: time.clone(),
                    faults: Default::default(),
                    filters: Default::default(),
                    seed,
                    inline_count,
                    crossline_count,
                    samples,
                    store_path: None,
                    chunk_shape: None,
                    rock_physics: rock.clone(),
                    geometry: Default::default(),
                },
            )[0]
        });
        JobPartitionPlan::from_config_chunk_aligned(config, ci)
    } else {
        JobPartitionPlan::from_config(config)
    };
    let json = plan.to_json().expect("serialize partition plan");
    if let Some(parent) = plan_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).expect("create plan dir");
        }
    }
    std::fs::write(plan_path, &json).expect("write partition plan");
    let back = JobPartitionPlan::from_json(&json).expect("parse plan");
    assert_eq!(back.worker_count, workers);
    println!(
        "wrote partition plan {} (workers={}, jobs={}, chunk_aligned={})",
        plan_path.display(),
        back.worker_count,
        back.partitions
            .iter()
            .map(|p| p.job_ids.len())
            .sum::<usize>(),
        chunked || chunk_i.is_some()
    );
}

/// Every flag a multi-process worker needs to rebuild `(rock, time,
/// geometry)`: [`rock_physics_args`], [`time_args`] unless
/// `--legacy-toy-depth` (which implies the legacy axis),
/// `--legacy-whole-voxels` when partial voxels are off on the layered
/// geometry (planar is whole-voxel and rejects the flag), and
/// `--toy-geometry`. The spawn site and the worker round-trip test both
/// call this, so a flag cannot reach one and miss the other.
pub fn worker_args(
    rock: &synthoseis_core::RockPhysicsConfig,
    time: &synthoseis_core::TimeConfig,
    geometry: synthoseis_core::ToyGeometry,
) -> Vec<String> {
    let mut a = rock_physics_args(rock);
    if !rock.legacy_toy_depth {
        a.extend(time_args(time));
    }
    if !rock.partial_voxels.enabled()
        && !rock.legacy_toy_depth
        && geometry == synthoseis_core::ToyGeometry::Layered
    {
        a.push("--legacy-whole-voxels".into());
    }
    a.extend(crate::cli_fold::fold_args(rock, geometry));
    a.extend(crate::cli_unconformity::unconformity_args(rock, geometry));
    a.push("--toy-geometry".into());
    a.push(geometry.as_str().into());
    a
}

/// CLI flags that rebuild `rock` in a worker process.
pub fn rock_physics_args(rock: &synthoseis_core::RockPhysicsConfig) -> Vec<String> {
    let mut a = Vec::new();
    if rock.legacy_toy_depth {
        a.push("--legacy-toy-depth".to_string());
        return a;
    }
    a.push("--mixing".into());
    a.push(
        match rock.mixing {
            synthoseis_core::MixingMethod::InverseVelocity => "inverse-velocity",
            synthoseis_core::MixingMethod::BackusModuli => "backus",
        }
        .into(),
    );
    if let synthoseis_core::NetToGross::Constant(v) = rock.net_to_gross {
        a.push("--net-to-gross".into());
        a.push(format!("{v:?}"));
    }
    a.push("--first-random-layer".into());
    a.push(rock.first_random_layer.to_string());
    if !rock.fluids {
        a.push("--no-fluids".into());
    }
    if rock.legacy_zoeppritz {
        a.push("--legacy-zoeppritz".into());
    }
    if rock.closures_per_layer {
        a.push("--closures-per-layer".into());
    }
    if rock.closures_unsegmented {
        a.push("--closures-unsegmented".into());
    }
    match rock.closure_minimum {
        synthoseis_core::ClosureMinimum::Scaled => {}
        synthoseis_core::ClosureMinimum::Legacy => a.push("--legacy-closure-minimum".into()),
        synthoseis_core::ClosureMinimum::Fixed(n) => {
            a.push("--min-closure-voxels".into());
            a.push(n.to_string());
        }
    }
    if rock.legacy_closure_contact_cap {
        a.push("--legacy-closure-contact-cap".into());
    }
    if !rock.salt && !rock.legacy_toy_depth {
        a.push("--no-salt".into());
    }
    if rock.salt_legacy_top_offset {
        a.push("--salt-legacy-top-offset".into());
    }
    if rock.salt_smooth_all_horizons {
        a.push("--salt-smooth-all-horizons".into());
    }
    if rock.salt_legacy_vs {
        a.push("--salt-legacy-vs".into());
    }
    if rock.salt_legacy_pv_maps {
        a.push("--legacy-salt-pv-maps".into());
    }
    if rock.fault_labels_through_salt {
        a.push("--fault-labels-through-salt".into());
    }
    if rock.legacy_salt_fault_order {
        a.push("--legacy-salt-fault-order".into());
    }
    a.extend(crate::cli_rock::rock_model_args(rock));
    // Partial voxels: the CLI always sets an explicit reflectivity.
    if rock.partial_voxels.enabled() {
        let r = rock.partial_voxels.reflectivity.expect("CLI partial voxels carry an explicit reflectivity");
        a.push("--partial-voxel-reflectivity".into());
        a.push(r.as_str().into());
    }
    // Planar workers derive `alternating` from `--toy-geometry planar`.
    if rock.lithology == synthoseis_core::ToyLithology::Markov {
        if let Some(f) = rock.sand_layer_fraction {
            a.push("--sand-layer-fraction".into());
            a.push(format!("{f:?}"));
        }
        a.push("--sand-layer-thickness".into());
        a.push(format!("{:?}", rock.sand_layer_thickness));
    } else {
        a.push("--toy-lithology".into());
        a.push("alternating".into());
    }
    a
}

/// CLI flags that rebuild `time` in a worker process (spec §2: forwarded
/// next to `--legacy-zoeppritz`).
pub fn time_args(time: &synthoseis_core::TimeConfig) -> Vec<String> {
    if !time.enabled {
        return vec!["--legacy-depth-as-time".into()];
    }
    let mut a = vec!["--dt-ms".to_string(), format!("{:?}", time.dt_ms)];
    if let Some(n) = time.samples {
        a.push("--twt-samples".into());
        a.push(n.to_string());
    }
    a.push("--twt-kernel".into());
    a.push(time.kernel.as_str().into());
    if time.legacy_filter_edges {
        a.push("--legacy-filter-edges".into());
    }
    if !time.nmo_stretch {
        a.push("--legacy-propagation".into());
    } else {
        if time.nmo_stretch_explicit {
            a.push("--nmo-stretch".into());
        }
        if time.stretch_max != synthoseis_core::pipeline::STRETCH_MAX_DEFAULT {
            a.push("--stretch-max".into());
            a.push(format!("{:?}", time.stretch_max));
        }
    }
    a
}

/// Returns true if multiprocess ran (caller should return).
pub fn maybe_run_multiprocess(
    multiprocess: bool,
    e2e: bool,
    chunked: bool,
    workers: usize,
    store: &Option<PathBuf>,
    partition_plan: &Option<PathBuf>,
    seed: u64,
    inline_count: usize,
    crossline_count: usize,
    samples: usize,
    chunk_shape: Option<[usize; 3]>,
    rock: &synthoseis_core::RockPhysicsConfig,
    geometry: synthoseis_core::ToyGeometry,
    time: &synthoseis_core::TimeConfig,
) -> bool {
    if !multiprocess {
        return false;
    }
    if !(e2e && chunked) {
        eprintln!("--multiprocess requires --e2e --chunked");
        std::process::exit(2);
    }
    if workers <= 1 {
        eprintln!("--multiprocess requires --workers N with N > 1");
        std::process::exit(2);
    }
    let store_path = store.clone().unwrap_or_else(|| {
        std::env::temp_dir().join(format!("synthoseis-mp-{}-{}.mdio", seed, workers))
    });
    let resolved = chunk_shape.or_else(|| {
        Some(synthoseis_core::pipeline_stream::resolve_chunk_shape(
            &synthoseis_core::pipeline::E2eConfig { maps_cache: Default::default(),
                time: time.clone(),
                faults: Default::default(),
                filters: Default::default(),
                seed,
                inline_count,
                crossline_count,
                samples,
                store_path: None,
                chunk_shape: None,
                rock_physics: rock.clone(),
                geometry: Default::default(),
            },
        ))
    });
    let cfg = synthoseis_core::pipeline::E2eConfig { maps_cache: Default::default(),
        time: time.clone(),
        faults: Default::default(),
        filters: Default::default(),
        seed,
        inline_count,
        crossline_count,
        samples,
        store_path: Some(store_path.clone()),
        chunk_shape: resolved,
        rock_physics: rock.clone(),
        geometry,
    };
    let (store_path, plan, _prep) = prepare_multiprocess_store(&cfg, workers, resolved)
        .unwrap_or_else(|e| {
            eprintln!("prepare multiprocess failed: {e}");
            std::process::exit(1);
        });
    let plan_path = partition_plan
        .clone()
        .unwrap_or_else(|| multiprocess_plan_path(&store_path));
    if plan_path != multiprocess_plan_path(&store_path) {
        std::fs::write(&plan_path, plan.to_json().expect("plan json"))
            .expect("write partition plan");
    }
    println!(
        "multiprocess prepare: store={} plan={} workers={}",
        store_path.display(),
        plan_path.display(),
        plan.worker_count
    );

    let exe = std::env::current_exe().expect("current_exe");
    let mut children = Vec::with_capacity(plan.worker_count);
    for wid in 0..plan.worker_count {
        let mut cmd = Command::new(&exe);
        cmd.arg("run")
            .arg("--e2e")
            .arg("--chunked")
            .arg("--worker-id")
            .arg(wid.to_string())
            .arg("--partition-plan")
            .arg(&plan_path)
            .arg("--store")
            .arg(&store_path)
            .arg("--seed")
            .arg(seed.to_string())
            .arg("--workers")
            .arg(workers.to_string())
            .args(worker_args(rock, time, geometry));
        if let Some([ci, cj, ck]) = resolved {
            cmd.arg("--chunk-i")
                .arg(ci.to_string())
                .arg("--chunk-j")
                .arg(cj.to_string())
                .arg("--chunk-k")
                .arg(ck.to_string());
        }
        let child = cmd.spawn().unwrap_or_else(|e| {
            eprintln!("spawn worker {wid}: {e}");
            std::process::exit(1);
        });
        children.push((wid, child));
    }
    for (wid, mut child) in children {
        let status = child.wait().unwrap_or_else(|e| {
            eprintln!("wait worker {wid}: {e}");
            std::process::exit(1);
        });
        if !status.success() {
            eprintln!("worker {wid} exited with {status}");
            std::process::exit(1);
        }
    }

    let (report, stats) = finalize_multiprocess_e2e(&cfg, &store_path).unwrap_or_else(|e| {
        eprintln!("finalize multiprocess failed: {e}");
        std::process::exit(1);
    });
    println!(
        "multiprocess e2e complete: seed={}, workers={}, shape={:?}, chunks={:?}, status={}, peak_temp_bytes={}, parity(iou={:.4}, agr={:.4}, mae={:.3e}, maxabs={:.3e})",
        seed,
        workers,
        report.volumes.shape,
        resolved,
        report.status,
        stats.peak_temp_bytes,
        report.parity.label_iou,
        report.parity.label_agreement,
        report.parity.angle_mae,
        report.parity.angle_max_abs
    );
    crate::cli_e2e::print_rock_summary(&cfg.rock_physics);
    crate::cli_e2e::print_geometry_summary(&cfg);
    crate::cli_e2e::print_time_summary(&cfg);
    if let Some(path) = report.store_path {
        println!(
            "wrote shared MDIO labels+angle-stack at {} (multi-process JobPartitionPlan, parity vs single-worker ok)",
            path.display()
        );
    }
    true
}

/// Apply the NMO stretch options (item 8a) to the parsed time config.
pub fn apply_propagation(
    time: &mut synthoseis_core::TimeConfig,
    nmo_stretch: bool,
    stretch_max: Option<f64>,
    legacy_propagation: bool,
) -> Result<(), String> {
    time.nmo_stretch = !legacy_propagation;
    time.nmo_stretch_explicit = nmo_stretch || stretch_max.is_some();
    if let Some(m) = stretch_max {
        time.stretch_max = m;
    }
    if !time.enabled && time.nmo_stretch_explicit {
        return Err(
            "--nmo-stretch / --stretch-max require the time axis (not --legacy-depth-as-time / --legacy-toy-depth)"
                .into(),
        );
    }
    if !(time.stretch_max.is_finite() && (0.1..=1.0).contains(&time.stretch_max)) {
        return Err(format!(
            "--stretch-max must be between 0.1 and 1.0 (got {})",
            time.stretch_max
        ));
    }
    Ok(())
}
