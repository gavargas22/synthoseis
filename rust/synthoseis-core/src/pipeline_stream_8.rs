/// Resolved post-convolution filters (designed once per run from
/// [`crate::pipeline::FilterConfig`]). See `docs/filters-port.md`.
#[derive(Debug, Clone, PartialEq)]
pub struct SeismicFilters {
    /// Bandpass corners `[low, high]` in Hz the bandpass was designed from
    /// (`None` = no bandpass); kept so NMO stretch can redesign it per angle.
    pub bandpass_hz: Option<[f64; 2]>,
    /// Butterworth order of the bandpass.
    pub bandpass_order: usize,
    /// NMO stretch amplitude factor applied after the bandpass (item 8a):
    /// `S = 1 / cos θ` when the bandpass replaces the Ricker, else 1.
    pub stretch_gain: f64,
    /// Legacy Butterworth bandpass (`filtfilt`, zero phase) along each trace.
    pub bandpass: Option<synthoseis_seismic::IirFilter>,
    /// Legacy lateral box filter size (`<= 1` = off).
    pub lateral_size: usize,
    /// Skip the Ricker convolution (bandpass on, `keep_ricker == false`):
    /// the tile is fused as raw reflectivity, then bandpassed (legacy chain).
    pub skip_wavelet: bool,
    /// Bandpass the first `nk - 1` samples only and write the trailing
    /// sample as 0 (legacy parity, see
    /// [`crate::pipeline::FilterConfig::bandpass_excludes_trailing_sample`]).
    pub exclude_trailing_sample: bool,
    /// Additive noise before the wavelet / bandpass (`None` = off).
    pub noise: Option<SeismicNoise>,
    /// Test hook for the dead-last-sample check (spec §3.7): `false` skips
    /// the final zero write of the trailing sample (the bandpass still
    /// reads only the first `nk - 1` samples). Always `true` in production.
    #[doc(hidden)]
    pub zero_trailing_sample: bool,
    /// Physical filter edges (time mode without
    /// [`crate::pipeline::TimeConfig::legacy_filter_edges`], filter-edge spec
    /// §4): the per-column chain runs on a padded buffer, all `nt` samples
    /// are filtered (no #36 zero) and noise is drawn in the pads. `false`
    /// on the legacy axis and under `--legacy-filter-edges`.
    pub physical_edges: bool,
    /// [`synthoseis_seismic::IirFilter::edge_pad`] of the bandpass (the
    /// `Pbp` part of the bottom pad; 0 without a bandpass or without
    /// [`SeismicFilters::physical_edges`]). Computed once per design.
    pub edge_pad: usize,
}

/// Resolved noise stage (see [`crate::pipeline::NoiseConfig`]).
#[derive(Debug, Clone, PartialEq)]
pub struct SeismicNoise {
    pub config: crate::pipeline::NoiseConfig,
    /// Effective noise seed ([`crate::pipeline::NoiseConfig::seed`] or
    /// [`E2eConfig::seed`]).
    pub seed: u64,
    /// Signal-to-noise ratio (dB).
    pub sn_db: f64,
    /// `data_std` (std of the raw reflectivity at
    /// [`crate::pipeline::NOISE_NORM_ANGLE_DEG`] below the seabed cutoff,
    /// see [`noise_signal_std`]). `None` until [`SeismicFilters::resolve`]
    /// computes it.
    pub data_std: Option<f64>,
}

impl SeismicNoise {
    /// The noise field at `angle_deg` (same seed and voxel counters for
    /// every angle, like legacy's shared `noise_0deg` / `noise_45deg`).
    ///
    /// # Panics
    /// If `data_std` has not been resolved.
    pub fn at_angle(&self, angle_deg: f64) -> synthoseis_seismic::WeightedNoise {
        let data_std = self
            .data_std
            .expect("noise data_std unresolved: build filters with SeismicFilters::resolve");
        let (w0, w45) = self.config.weights(angle_deg);
        synthoseis_seismic::WeightedNoise::new(self.seed, w0, w45, data_std, self.sn_db)
    }
}

impl SeismicFilters {
    /// The filters of the stack at `angle_deg` with NMO stretch (item 8a):
    /// `Some` copy whose bandpass is redesigned with corners × cos θ, plus
    /// the gain `S = 1 / cos θ` when the bandpass replaces the Ricker
    /// (spectrum `S·B(S f)`). With the Ricker kept, the stretched Ricker
    /// already carries the factor S, so the bandpass gets no gain.
    /// `None` when stretch is inactive, θ = 0, or there is no bandpass and
    /// no gain to apply (the caller keeps `self`).
    pub fn stretched(
        &self,
        axis: Option<&crate::pipeline::TimeAxis>,
        angle_deg: f64,
    ) -> Option<Self> {
        let axis = axis?;
        let s = crate::time_mode::stretch_factor(axis, angle_deg)?;
        let mut out = self.clone();
        if let Some([low, high]) = self.bandpass_hz {
            let c = 1.0 / s;
            let f = synthoseis_seismic::butterworth_bandpass(
                low * c,
                high * c,
                synthoseis_seismic::legacy_digitisation_ms(axis.dt_ms),
                self.bandpass_order,
            )
            .unwrap_or_else(|e| panic!("stretched bandpass {}-{} Hz at {angle_deg} deg: {e}", low * c, high * c));
            if self.physical_edges {
                out.edge_pad = f.edge_pad().unwrap_or_else(|e| panic!("stretched bandpass edge pad: {e}"));
            }
            out.bandpass = Some(f);
        }
        out.stretch_gain = if self.skip_wavelet { s } else { 1.0 };
        Some(out)
    }


    /// Validate `cfg.filters` and design the bandpass (`Ok(None)` when the
    /// filters are disabled).
    ///
    /// Also validates the time settings ([`E2eConfig::validate_time`]), so
    /// every `run_*` entry point rejects an invalid time axis. In time mode
    /// the bandpass is designed at `dt` and runs on the `nt`-sample traces.
    pub fn from_config(cfg: &E2eConfig) -> Result<Option<Self>, String> {
        cfg.validate_time()?;
        let fc = &cfg.filters;
        if cfg.time_enabled() && fc.bandpass_trailing_sample {
            return Err(
                "bandpass_trailing_sample (--bandpass-trailing-sample) reproduces the pre-#36 legacy axis and requires --legacy-depth-as-time".into(),
            );
        }
        if !fc.enabled() {
            return Ok(None);
        }
        let physical_edges = cfg.time_axis().is_some_and(|a| !a.legacy_filter_edges);
        let nk_out = cfg.output_samples();
        let mut edge_pad = 0;
        let bandpass = match fc.bandpass_hz {
            Some([low, high]) => {
                let f = synthoseis_seismic::butterworth_bandpass(
                    low,
                    high,
                    synthoseis_seismic::legacy_digitisation_ms(cfg.digi_ms()),
                    fc.bandpass_order,
                )
                .map_err(|e| format!("bandpass {low}-{high} Hz: {e}"))?;
                if physical_edges {
                    // Zero continuation above and the model below work for
                    // any nt >= 1: no padlen check (spec §5).
                    edge_pad = f
                        .edge_pad()
                        .map_err(|e| format!("bandpass {low}-{high} Hz: {e}"))?;
                }
                // Samples the bandpass actually sees (legacy parity mode
                // excludes the trailing reflectivity sample).
                let filtered = if fc.bandpass_excludes_trailing_sample() {
                    nk_out.saturating_sub(1)
                } else {
                    nk_out
                };
                if !physical_edges && filtered <= f.padlen() {
                    return Err(format!(
                        "bandpass order {} needs more than {} filtered samples per trace (got {} of {} samples)",
                        fc.bandpass_order,
                        f.padlen(),
                        filtered,
                        nk_out
                    ));
                }
                Some(f)
            }
            None => None,
        };
        let noise = match fc.noise.snr_db {
            Some(db) if !db.is_finite() => {
                return Err(format!("noise S/N must be finite (got {db} dB)"));
            }
            Some(sn_db) => Some(SeismicNoise {
                config: fc.noise.clone(),
                seed: fc.noise.seed.unwrap_or(cfg.seed),
                sn_db,
                data_std: None,
            }),
            None => None,
        };
        Ok(Some(Self {
            bandpass_hz: fc.bandpass_hz,
            bandpass_order: fc.bandpass_order,
            stretch_gain: 1.0,
            bandpass,
            lateral_size: fc.lateral_size.max(1),
            skip_wavelet: fc.skips_ricker(),
            exclude_trailing_sample: fc.bandpass_excludes_trailing_sample() && !physical_edges,
            noise,
            zero_trailing_sample: true,
            physical_edges,
            edge_pad,
        }))
    }

    /// [`SeismicFilters::from_config`] plus the global noise statistics
    /// ([`noise_signal_std`]) when noise is on. Use this wherever tiles are
    /// fused; `labels` must be [`generate_labels`]`(cfg)`.
    pub fn resolve(
        cfg: &E2eConfig,
        labels: &[u8],
        shape: [usize; 3],
    ) -> Result<Option<Self>, String> {
        let mut f = Self::from_config(cfg)?;
        if let Some(n) = f.as_mut().and_then(|f| f.noise.as_mut()) {
            n.data_std = Some(noise_signal_std(cfg, labels, shape));
        }
        Ok(f)
    }

    /// The wavelet to fuse with: `wavelet`, or [`synthoseis_gpu::NO_WAVELET`]
    /// (identity: raw reflectivity) when the Ricker convolution is skipped.
    pub fn wavelet<'a>(&self, wavelet: &'a [f64]) -> &'a [f64] {
        if self.skip_wavelet {
            synthoseis_gpu::NO_WAVELET
        } else {
            wavelet
        }
    }

    /// Filter one fused source tile in place (bandpass on every trace).
    ///
    /// With [`SeismicFilters::exclude_trailing_sample`] only the first
    /// `nk - 1` samples of each trace are filtered (legacy `rfc_raw` has
    /// `nk - 1` samples) and the trailing sample is set to 0.
    fn bandpass_traces(&self, src: &mut [f32], nk: usize) {
        let Some(f) = &self.bandpass else {
            return;
        };
        if self.exclude_trailing_sample {
            let mut scratch = Vec::new();
            for trace in src.chunks_exact_mut(nk) {
                let (body, last) = trace.split_at_mut(nk - 1);
                f.filtfilt_f32(body, &mut scratch)
                    .expect("trace length validated in SeismicFilters::from_config");
                if self.zero_trailing_sample {
                    last[0] = 0.0;
                }
            }
        } else {
            f.filtfilt_traces_f32(src, nk)
                .expect("trace length validated in SeismicFilters::from_config");
        }
    }
}

/// Resolved filters for `cfg` (`None` when disabled). Noise statistics are
/// not resolved here; use [`SeismicFilters::resolve`] when noise may be on.
///
/// # Panics
/// On an invalid [`crate::pipeline::FilterConfig`]; the `run_*` entry points
/// validate first and return an error instead.
pub fn seismic_filters(cfg: &E2eConfig) -> Option<SeismicFilters> {
    SeismicFilters::from_config(cfg).unwrap_or_else(|e| panic!("invalid FilterConfig: {e}"))
}

/// Noise normalisation `data_std`: population std of the raw reflectivity at
/// [`crate::pipeline::NOISE_NORM_ANGLE_DEG`] over samples `k >= seabed` of
/// the `nk - 1` Zoeppritz samples per trace (legacy `rfc_raw` has no pad
/// sample). With [`crate::pipeline::NoiseConfig::legacy_seabed`] the cutoff
/// is the exact legacy `k >= wb / (digi + 15) * digi`
/// ([`synthoseis_seismic::legacy_noise_mask_threshold`]).
///
/// One streaming pass: inline rows are fused one at a time (memory = one
/// `nj x nk` row) and reduced with Welford in fixed global `(i, j, k)` order,
/// so the value is independent of chunk shape and worker count; every
/// worker / process recomputes the same bits.
///
/// In time mode (spec §3.6) the statistic is taken over the first `nt - 1`
/// samples of the time-domain raw reflectivity, and the per-column cutoff is
/// the seabed **time** sample `T_sb / dt` (T interpolated at the seabed
/// depth), fed through the same threshold formula at `digi = dt`.
pub fn noise_signal_std(cfg: &E2eConfig, labels: &[u8], shape: [usize; 3]) -> f64 {
    let [ni, nj, nz] = shape;
    let trends = elastic_model(cfg, labels, shape);
    let nk = trends.output_nk(nz);
    let digi = cfg.digi_ms();
    let seabed = fault_seabed(cfg);
    let noise = &cfg.filters.noise;
    let mut row = vec![0.0f32; nj * nk];
    let mut ws = WorkingSetStats::default();
    let mut acc = synthoseis_seismic::RunningStats::default();
    for i in 0..ni {
        fuse_tile_local(
            labels,
            shape,
            i,
            i + 1,
            0,
            nj,
            &trends,
            synthoseis_gpu::NO_WAVELET,
            crate::pipeline::NOISE_NORM_ANGLE_DEG,
            &mut row,
            &mut ws,
        );
        let twt = trends
            .time()
            .map(|a| crate::time_mode::tile_twt(&trends, labels, shape, i, i + 1, 0, nj, &a));
        for j in 0..nj {
            let sb = seabed[i * nj + j];
            let sb = match (&twt, trends.time()) {
                (Some(t), Some(a)) => {
                    crate::time_mode::twt_at(&t[j * (nz + 1)..(j + 1) * (nz + 1)], sb) / a.dt_ms
                }
                _ => sb,
            };
            let thr = noise.mask_threshold(sb, digi);
            for (k, &v) in row[j * nk..(j + 1) * nk - 1].iter().enumerate() {
                if k as f64 >= thr {
                    acc.push(v as f64);
                }
            }
        }
    }
    acc.std()
}

/// The noise field the pipeline adds to the raw reflectivity at `angle_deg`
/// (`None` when noise is off). Full `(ni, nj, nk)` volume; for tests, QC and
/// statistics.
pub fn generate_noise(cfg: &E2eConfig, angle_deg: f64) -> Option<Vec<f32>> {
    cfg.filters.noise.enabled().then_some(())?;
    let (labels, shape) = generate_labels(cfg);
    let f = SeismicFilters::resolve(cfg, &labels, shape)
        .unwrap_or_else(|e| panic!("invalid FilterConfig: {e}"))?;
    let noise = f.noise?.at_angle(angle_deg);
    let _ = shape;
    let oshape = cfg.output_shape();
    let [ni, nj, nk] = oshape;
    let mut out = vec![0.0f32; ni * nj * nk];
    noise.add_to_tile(&mut out, (0, ni), (0, nj), oshape);
    Some(out)
}

/// Convolve every `nk`-sample trace of `src` with `wavelet` in place,
/// exactly like the fused CPU kernel (f32 -> f64 `convolve_same_1d` -> f32).
fn convolve_traces_in_place(src: &mut [f32], nk: usize, wavelet: &[f64]) {
    let mut trace = vec![0.0f64; nk];
    for t in src.chunks_exact_mut(nk) {
        for (d, &s) in trace.iter_mut().zip(t.iter()) {
            *d = s as f64;
        }
        let conv = synthoseis_seismic::convolve_same_1d(&trace, wavelet);
        for (d, &c) in t.iter_mut().zip(conv.iter()) {
            *d = c as f32;
        }
    }
}

/// Wavelet the pipeline convolves with for `cfg`: `wavelet`, or the empty
/// [`synthoseis_gpu::NO_WAVELET`] (no convolution) when the bandpass is on and
/// [`crate::pipeline::FilterConfig::keep_ricker`] is off.
pub fn effective_wavelet<'a>(cfg: &E2eConfig, wavelet: &'a [f64]) -> &'a [f64] {
    if cfg.filters.skips_ricker() {
        synthoseis_gpu::NO_WAVELET
    } else {
        wavelet
    }
}

/// Raw reflectivity stack for `cfg` at `angle_deg`: fused elastic →
/// Zoeppritz with no wavelet and no filters (the legacy `rfc_raw` angle
/// cube). This is the input the legacy `postprocess_rfc_cubes` bandpasses;
/// used for parity checks and QC. Memory is the full `(ni, nj, nk)` output.
///
/// In time mode this is the time-domain raw reflectivity `(ni, nj, nt)`.
///
/// Does not call [`synthoseis_rpm::reset_run_records`]: it adds to the
/// process-wide per-run records (minimum Vp, NaN-guard count). Run entries
/// (`run_e2e*`, [`crate::run_worker_partition`]) reset them first; a direct
/// caller must call `synthoseis_rpm::reset_run_records()` itself before
/// each run.
pub fn generate_reflectivity(cfg: &E2eConfig, angle_deg: f64) -> Vec<f32> {
    let (labels, shape) = generate_labels(cfg);
    let [ni, nj, _] = shape;
    let trends = elastic_model(cfg, &labels, shape);
    let nk = cfg.output_samples();
    let mut out = vec![0.0f32; ni * nj * nk];
    let mut stats = WorkingSetStats::default();
    fuse_tile_local(
        &labels,
        shape,
        0,
        ni,
        0,
        nj,
        &trends,
        synthoseis_gpu::NO_WAVELET,
        angle_deg,
        &mut out,
        &mut stats,
    );
    out
}

/// Apply the optional bandpass + lateral filter to a whole `(ni, nj, nk)`
/// angle stack in place (classic full-cube path). No-op when disabled. Noise
/// is added before the wavelet by the caller (see
/// [`crate::pipeline::generate_tiny_cube`]).
///
/// This is the window-only chain: it matches production on the legacy axis
/// and under [`crate::pipeline::TimeConfig::legacy_filter_edges`]. The
/// time-mode default (physical filter edges) needs the reflectivity below
/// the window, which only the fused paths ([`fuse_tile_filtered`]) compute.
pub fn apply_filters_to_volume(cfg: &E2eConfig, volume: &mut [f32]) {
    let Some(f) = seismic_filters(cfg) else {
        return;
    };
    let shape = cfg.output_shape();
    f.bandpass_traces(volume, shape[2]);
    if f.lateral_size > 1 {
        let out = synthoseis_seismic::lateral_uniform_volume(volume, shape, f.lateral_size);
        volume.copy_from_slice(&out);
    }
}

/// Fuse output tile `[i0, i1) x [j0, j1)` and apply the optional
/// post-convolution filters.
///
/// With `filters == None` this is exactly [`fuse_tile_local`]. Otherwise the
/// tile is fused (as raw reflectivity when [`SeismicFilters::skip_wavelet`],
/// i.e. the bandpass replaces the Ricker wavelet) with a lateral halo (the
/// columns the box filter reads, including reflected boundary columns; see
/// [`synthoseis_seismic::lateral_source_range`]), every halo trace is
/// bandpassed, and the lateral filter is evaluated for the tile's own
/// columns. With [`SeismicFilters::noise`] the halo is fused as raw
/// reflectivity, the counter-based noise is added, and the wavelet (unless
/// skipped) is convolved before the bandpass (legacy order). Fusing, noise
/// and bandpassing are per-trace functions of the labels and global voxel
/// indices, so recomputing the halo gives exactly the values a neighbouring
/// tile, strip worker or process computes: the output is bit-identical for
/// any chunk shape and worker count, with memory bounded by the halo tile.
#[allow(clippy::too_many_arguments)]
pub fn fuse_tile_filtered(
    labels: &[u8],
    shape: [usize; 3],
    i0: usize,
    i1: usize,
    j0: usize,
    j1: usize,
    trends: &ElasticModel,
    wavelet: &[f64],
    angle_deg: f64,
    filters: Option<&SeismicFilters>,
    tile_out: &mut [f32],
    stats: &mut WorkingSetStats,
) {
    let [ni, nj, nz] = shape;
    // Output samples per trace (`nt` in time mode) and the output shape the
    // noise keys, the bandpass and the lateral filter run on.
    let nk = trends.output_nk(nz);
    let oshape = [ni, nj, nk];
    let n_out = (i1 - i0) * (j1 - j0) * nk;
    let tile_out = &mut tile_out[..n_out];
    // NMO stretch (item 8a): per-angle stretched Ricker, and per-angle
    // stretched bandpass (corners × cos θ; gain S when the bandpass is the
    // wavelet). Inactive: both are borrowed unchanged (master bits).
    let stretched = crate::time_mode::stretch_wavelet(trends.time(), wavelet, angle_deg);
    let wavelet: &[f64] = &stretched;
    let stretched_filters = filters.and_then(|f| f.stretched(trends.time(), angle_deg));
    let filters = stretched_filters.as_ref().or(filters);
    let Some(f) = filters else {
        fuse_tile_local(
            labels, shape, i0, i1, j0, j1, trends, wavelet, angle_deg, tile_out, stats,
        );
        return;
    };
    let (si0, si1) = synthoseis_seismic::lateral_source_range(i0, i1, ni, f.lateral_size);
    let (sj0, sj1) = synthoseis_seismic::lateral_source_range(j0, j1, nj, f.lateral_size);
    let mut src = vec![0.0f32; (si1 - si0) * (sj1 - sj0) * nk];
    let wavelet = f.wavelet(wavelet);
    if let (true, Some(axis)) = (f.physical_edges, trends.time()) {
        // Physical edges (filter-edge spec §4): noise, wavelet and bandpass
        // run per column on the padded `Pt + nt + Pb` buffer (column
        // scratch); the halo tile keeps the `nt` window for the lateral
        // filter. The working set counts the filtered halo at the padded
        // length (spec §5), plus the lateral intermediate and the column
        // scratch.
        let noise = f.noise.as_ref().map(|n| n.at_angle(angle_deg));
        let chain = crate::time_mode::TraceChain {
            wavelet,
            noise,
            bandpass: f.bandpass.as_ref(),
            pads: crate::time_mode::EdgePads::for_chain(
                axis,
                wavelet,
                f.bandpass.as_ref().map(|_| f.edge_pad),
                noise.is_some(),
            ),
        };
        let padded = chain.pads.len(nk);
        let halo_traces = (si1 - si0) * (sj1 - sj0);
        stats.observe(halo_traces * padded * 4 * 2 + padded * (4 + 8 * 4));
        crate::time_mode::fuse_tile_time_chain(
            trends, labels, shape, si0, si1, sj0, sj1, &chain, angle_deg, &mut src,
        );
        apply_stretch_gain(&mut src, f.stretch_gain);
        synthoseis_seismic::lateral_uniform_tile(
            &src,
            (si0, si1),
            (sj0, sj1),
            oshape,
            (i0, i1),
            (j0, j1),
            f.lateral_size,
            tile_out,
        );
        return;
    }
    // Halo tile + lateral intermediate + filtfilt scratch.
    stats.observe(src.capacity() * 4 * 2 + (nk + 2 * 64) * 8 * 2);
    match &f.noise {
        None => fuse_tile_local(
            labels, shape, si0, si1, sj0, sj1, trends, wavelet, angle_deg, &mut src, stats,
        ),
        Some(noise) => {
            // Legacy order: raw reflectivity + noise, then (optionally) the
            // wavelet, then the bandpass. Noise is keyed by the global voxel
            // index, so halo columns get the same noise as their owner tile.
            fuse_tile_local(
                labels,
                shape,
                si0,
                si1,
                sj0,
                sj1,
                trends,
                synthoseis_gpu::NO_WAVELET,
                angle_deg,
                &mut src,
                stats,
            );
            noise
                .at_angle(angle_deg)
                .add_to_tile(&mut src, (si0, si1), (sj0, sj1), oshape);
            if !wavelet.is_empty() {
                convolve_traces_in_place(&mut src, nk, wavelet);
            }
        }
    }
    f.bandpass_traces(&mut src, nk);
    apply_stretch_gain(&mut src, f.stretch_gain);
    synthoseis_seismic::lateral_uniform_tile(
        &src,
        (si0, si1),
        (sj0, sj1),
        oshape,
        (i0, i1),
        (j0, j1),
        f.lateral_size,
        tile_out,
    );
}

/// NMO stretch gain `S` on the bandpass-as-wavelet path (item 8a), in place.
/// `gain == 1.0` leaves every sample untouched (bit for bit).
fn apply_stretch_gain(src: &mut [f32], gain: f64) {
    if gain != 1.0 {
        for v in src.iter_mut() {
            *v = (*v as f64 * gain) as f32;
        }
    }
}
