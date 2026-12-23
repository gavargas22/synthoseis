//! NMO stretch (roadmap item 8a, spec "attenuation (constant Q) and NMO
//! stretch" §4): T4 stretch frequency, T6 / T6b stretched wavelet and
//! bandpass, T7 stretch mute, T11 chunk invariance, T13 labels never move,
//! T14 θ = 0 limit, plus the legacy depth-as-time axis staying inactive.

use synthoseis_core::pipeline::{E2eConfig, FilterConfig, TimeConfig, RICKER_PEAK_HZ};
use synthoseis_core::pipeline_stream::{generate_angle_stack_from_labels, generate_labels};
use synthoseis_core::{run_e2e_geometry_once_seismic_many, FaultConfig};
use synthoseis_seismic::{butterworth_bandpass, nmo_stretch_factor, ricker, stretched_ricker};

fn cfg(seed: u64, shape: [usize; 3]) -> E2eConfig {
    E2eConfig {
        seed,
        inline_count: shape[0],
        crossline_count: shape[1],
        samples: shape[2],
        faults: FaultConfig::legacy_with_count(3),
        ..E2eConfig::default()
    }
}

fn with_stretch(mut c: E2eConfig, on: bool) -> E2eConfig {
    c.time.nmo_stretch = on;
    c
}

fn stack(c: &E2eConfig, angle: f64) -> Vec<f32> {
    let (labels, shape) = generate_labels(c);
    generate_angle_stack_from_labels(c, &labels, shape, angle).0.angle_stack
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Amplitude spectrum |X(f)| on a zero-padded grid (nfft points).
fn spectrum(x: &[f64], nfft: usize, dt_s: f64) -> (Vec<f64>, Vec<f64>) {
    let n = nfft;
    let mut re = vec![0.0; n / 2 + 1];
    let mut im = vec![0.0; n / 2 + 1];
    for k in 0..=n / 2 {
        for (i, &v) in x.iter().enumerate() {
            let p = -2.0 * std::f64::consts::PI * (k as f64) * (i as f64) / n as f64;
            re[k] += v * p.cos();
            im[k] += v * p.sin();
        }
    }
    let f = (0..=n / 2).map(|k| k as f64 / (n as f64 * dt_s)).collect();
    let a = re.iter().zip(&im).map(|(r, i)| (r * r + i * i).sqrt()).collect();
    (f, a)
}

/// Complex spectrum on a zero-padded grid.
fn cspectrum(x: &[f64], nfft: usize) -> Vec<(f64, f64)> {
    (0..=nfft / 2)
        .map(|k| {
            let (mut re, mut im) = (0.0, 0.0);
            for (i, &v) in x.iter().enumerate() {
                let p = -2.0 * std::f64::consts::PI * (k as f64) * (i as f64) / nfft as f64;
                re += v * p.cos();
                im += v * p.sin();
            }
            (re, im)
        })
        .collect()
}


/// Peak frequency from a quadratic least-squares fit over the bins within
/// ±`half_hz` of the largest bin (robust on a flat-topped estimate).
fn peak_freq_fit(f: &[f64], a: &[f64], half_hz: f64) -> f64 {
    let k = (1..a.len() - 1).max_by(|&i, &j| a[i].partial_cmp(&a[j]).unwrap()).unwrap();
    let idx: Vec<usize> = (0..a.len()).filter(|&i| (f[i] - f[k]).abs() <= half_hz && a[i] > 0.0).collect();
    // normal equations for y = c0 + c1 x + c2 x^2, x = f - f[k]
    let mut m = [[0.0f64; 4]; 3];
    for &i in &idx {
        let x = f[i] - f[k];
        let p = [1.0, x, x * x];
        for r in 0..3 {
            for cc in 0..3 {
                m[r][cc] += p[r] * p[cc];
            }
            m[r][3] += p[r] * a[i];
        }
    }
    for col in 0..3 {
        let piv = (col..3).max_by(|&x, &y| m[x][col].abs().partial_cmp(&m[y][col].abs()).unwrap()).unwrap();
        m.swap(col, piv);
        for r in 0..3 {
            if r != col {
                let q = m[r][col] / m[col][col];
                for cc in col..4 {
                    m[r][cc] -= q * m[col][cc];
                }
            }
        }
    }
    let c1 = m[1][3] / m[1][1];
    let c2 = m[2][3] / m[2][2];
    f[k] - c1 / (2.0 * c2)
}

fn centroid(f: &[f64], a: &[f64]) -> f64 {
    let num: f64 = f.iter().zip(a).map(|(f, a)| f * a).sum();
    let den: f64 = a.iter().sum();
    num / den
}


#[test]
fn t6_stretched_ricker_matches_analytic_dilation() {
    for dt_ms in [4.0, 2.0] {
        let dt = dt_ms / 1000.0;
        let w0 = ricker(RICKER_PEAK_HZ, dt_ms, 1);
        let (_, a0) = spectrum(&w0, 16384, dt);
        for th in [15.0_f64, 30.0, 45.0] {
            let s = nmo_stretch_factor(th);
            let ws = stretched_ricker(RICKER_PEAK_HZ, th, dt_ms);
            // Spectral check: |W_s(f)| vs S |W_0(S f)| (peak-preserving dilation).
            let (f, a_s) = spectrum(&ws, 16384, dt);
            let mut worst = 0.0_f64;
            for (k, &fk) in f.iter().enumerate() {
                let target = s * fk;
                if a_s[k] < 0.01 * a_s.iter().cloned().fold(0.0, f64::max) {
                    continue;
                }
                // interpolate a0 at target
                let x = target / (f[1] - f[0]);
                let i = x.floor() as usize;
                if i + 1 >= a0.len() {
                    continue;
                }
                let v = a0[i] + (a0[i + 1] - a0[i]) * (x - i as f64);
                worst = worst.max((a_s[k] - s * v).abs());
            }
            let rel = worst / a_s.iter().cloned().fold(0.0, f64::max);
            println!("T6 dt {dt_ms} theta {th}: max |A_s - S A0(Sf)| / peak = {rel:.4}");
            assert!(rel <= 0.02, "T6 dt {dt_ms} theta {th}: {rel}");
        }
    }
}


/// T4 / T5: the stack at θ is the raw time reflectivity at θ convolved with
/// the angle's wavelet, so the estimated wavelet spectrum
/// |A_stack(f)| / |A_refl(f)| (average amplitude spectra, bins where the
/// reflectivity spectrum is ≥ 10 % of its peak) carries the wavelet. Its
/// peak frequency and centroid, relative to the θ = 0 stack, must equal
/// cos θ within 0.5 %.
fn t4_case(label: &str, c: E2eConfig) {
    let dt_s = c.time.dt_ms / 1000.0;
    let nt = c.output_samples();
    let wavelet_spectrum = |th: f64| -> (Vec<f64>, Vec<f64>) {
        // Per trace, the complex ratio stack / reflectivity is the wavelet
        // (stationary convolution); average it over traces where the
        // reflectivity spectrum is strong, then take the magnitude.
        let st = stack(&c, th);
        let rf = synthoseis_core::generate_reflectivity(&c, th);
        let nfft = 16384;
        let nbin = nfft / 2 + 1;
        let mut acc = vec![(0.0f64, 0.0f64); nbin];
        let mut wsum = vec![0.0f64; nbin];
        for (a, r) in st.chunks_exact(nt).zip(rf.chunks_exact(nt)) {
            let xa: Vec<f64> = a.iter().map(|&v| v as f64).collect();
            let xr: Vec<f64> = r.iter().map(|&v| v as f64).collect();
            let ca = cspectrum(&xa, nfft);
            let cr = cspectrum(&xr, nfft);
            let rmax = cr.iter().map(|&(x, y)| (x * x + y * y).sqrt()).fold(0.0, f64::max);
            for k in 0..nbin {
                let (rr, ri) = cr[k];
                let m2 = rr * rr + ri * ri;
                if m2.sqrt() < 0.10 * rmax {
                    continue;
                }
                let (ar, ai) = ca[k];
                // a / r
                acc[k].0 += (ar * rr + ai * ri) / m2;
                acc[k].1 += (ai * rr - ar * ri) / m2;
                wsum[k] += 1.0;
            }
        }
        let f: Vec<f64> = (0..nbin).map(|k| k as f64 / (nfft as f64 * dt_s)).collect();
        let w = acc.iter().zip(&wsum).map(|(&(x, y), &n)| if n > 0.0 { (x * x + y * y).sqrt() / n } else { 0.0 }).collect();
        (f, w)
    };
    let (f, w0) = wavelet_spectrum(0.0);
    let (p0, c0) = (peak_freq_fit(&f, &w0, 6.0), centroid(&f, &w0));
    let mut ok = true;
    for th in [0.0_f64, 15.0, 30.0, 45.0] {
        let (f, w) = wavelet_spectrum(th);
        let (p, ce) = (peak_freq_fit(&f, &w, 6.0), centroid(&f, &w));
        let ct = th.to_radians().cos();
        println!(
            "T4/T5 {label} theta {th}: wavelet peak {p:.3} Hz ratio {:.4}, centroid {ce:.3} Hz ratio {:.4} (cos {ct:.4})",
            p / p0,
            ce / c0
        );
        if (p / p0 / ct - 1.0).abs() > 0.005 || (ce / c0 / ct - 1.0).abs() > 0.005 {
            ok = false;
        }
    }
    assert!(ok, "{label}: wavelet frequency ratio differs from cos(theta) by more than 0.5%");
}

#[test]
fn t4_stretch_frequency_constant_velocity_column() {
    let mut c = cfg(7, [16, 16, 256]);
    c.time.constant_twt_vp = Some(2500.0);
    t4_case("constant-v", c);
}

#[test]
fn t5_stretch_in_layered_velocity() {
    // Default layered model (depth-dependent Vp): S depends only on the
    // incidence angle, not on the overburden.
    t4_case("layered", cfg(7, [16, 16, 256]));
}

#[test]
fn t6b_scaled_butterworth() {
    let dt_ms = 4.0;
    let dt = dt_ms / 1000.0;
    let nfft = 16384;
    // impulse response of zero-phase filtfilt
    let response = |low: f64, high: f64| -> Vec<f64> {
        let f = butterworth_bandpass(low, high, synthoseis_seismic::legacy_digitisation_ms(dt_ms), 4).unwrap();
        let n = 4096;
        let mut x = vec![0.0f32; n];
        x[n / 2] = 1.0;
        let mut scratch: Vec<f64> = Vec::new();
        f.filtfilt_f32(&mut x, &mut scratch).unwrap();
        let y: Vec<f64> = x.iter().map(|&v| v as f64).collect();

        y
    };
    let b0 = response(4.0, 30.0);
    let (_, a0) = spectrum(&b0, nfft, dt);
    for th in [15.0_f64, 30.0, 45.0] {
        let s = nmo_stretch_factor(th);
        let c = 1.0 / s;
        let bs = response(4.0 * c, 30.0 * c);
        let (f, a_s) = spectrum(&bs, nfft, dt);
        let mut num = 0.0;
        let mut den = 0.0;
        for (k, &fk) in f.iter().enumerate() {
            if fk < 4.0 * c || fk > 30.0 * c {
                continue;
            }
            let x = s * fk / (f[1] - f[0]);
            let i = x.floor() as usize;
            let v = a0[i] + (a0[i + 1] - a0[i]) * (x - i as f64);
            num += (a_s[k] - v) * (a_s[k] - v);
            den += v * v;
        }
        let rel = (num / den).sqrt();
        println!("T6b theta {th}: passband L2 rel {rel:.4}");
        assert!(rel <= 0.02, "T6b theta {th}: {rel}");
    }
}

#[test]
fn t7_stretch_mute_angle_limit() {
    let mut c = cfg(1, [8, 8, 64]);
    c.time.stretch_max = 0.5;
    assert!(c.validate_propagation(&[0.0, 15.0, 30.0, 45.0, 48.0]).is_ok());
    assert!(c.validate_propagation(&[48.5]).is_err());
    c.time.stretch_max = 1.0;
    assert!(c.validate_propagation(&[60.0]).is_ok());
    assert!(c.validate_propagation(&[60.5]).is_err());
    c.time.stretch_max = 0.05;
    assert!(c.validate_propagation(&[]).is_err());
    // legacy switch: no limit
    c.time.stretch_max = 0.5;
    c.time.nmo_stretch = false;
    assert!(c.validate_propagation(&[60.0]).is_ok());
}

#[test]
fn t14_theta_zero_is_unstretched_and_t13_labels_never_move() {
    for seed in [1, 7, 13] {
        let c = cfg(seed, [32, 32, 128]);
        let off = with_stretch(c.clone(), false);
        let (l_on, shape) = generate_labels(&c);
        let on0 = generate_angle_stack_from_labels(&c, &l_on, shape, 0.0);
        let off0 = generate_angle_stack_from_labels(&off, &l_on, shape, 0.0);
        assert_eq!(bits(&on0.0.angle_stack), bits(&off0.0.angle_stack), "T14 seed {seed}");
        for a in [15.0, 30.0] {
            let x = generate_angle_stack_from_labels(&c, &l_on, shape, a);
            let y = generate_angle_stack_from_labels(&off, &l_on, shape, a);
            assert_eq!(x.0.labels, y.0.labels, "T13 labels seed {seed} angle {a}");
            assert_ne!(bits(&x.0.angle_stack), bits(&y.0.angle_stack), "stretch changes stacks seed {seed} angle {a}");
        }
        assert_eq!(
            synthoseis_core::time_mode::generate_output_masks(&c),
            synthoseis_core::time_mode::generate_output_masks(&off)
        );
    }
}

#[test]
fn t11_chunk_invariance() {
    let angles = [0.0, 15.0, 30.0];
    let mut c = cfg(7, [64, 64, 256]);
    c.filters = FilterConfig {
        bandpass_hz: Some([4.0, 30.0]),
        lateral_size: 3,
        ..FilterConfig::default()
    };
    let run = |c: &E2eConfig| run_e2e_geometry_once_seismic_many(c, &angles).unwrap().0;
    let whole = run(&c);
    let mut chunked = c.clone();
    chunked.chunk_shape = Some([16, 8, 64]);
    let ch = run(&chunked);
    for (a, b) in whole.stacks.iter().zip(&ch.stacks) {
        assert_eq!(bits(&a.volumes.angle_stack), bits(&b.volumes.angle_stack));
    }
    // bandpass + keep ricker path too
    let mut k = c.clone();
    k.filters.keep_ricker = true;
    let a = run(&k);
    k.chunk_shape = Some([7, 9, 64]);
    let b = run(&k);
    for (x, y) in a.stacks.iter().zip(&b.stacks) {
        assert_eq!(bits(&x.volumes.angle_stack), bits(&y.volumes.angle_stack));
    }
}

#[test]
fn legacy_depth_axis_is_inactive_by_default_and_explicit_is_error() {
    let mut c = cfg(3, [16, 16, 64]);
    c.time = TimeConfig::legacy();
    assert!(!c.nmo_stretch_active());
    assert!(c.validate_propagation(&[30.0]).is_ok());
    c.time.nmo_stretch_explicit = true;
    assert!(c.validate_propagation(&[]).is_err());
}

#[test]
fn bandpass_paths_run_with_stretch() {
    let mut c = cfg(7, [24, 20, 128]);
    c.filters.bandpass_hz = Some([4.0, 30.0]);
    let off = with_stretch(c.clone(), false);
    let a = stack(&c, 30.0);
    let b = stack(&off, 30.0);
    assert_ne!(bits(&a), bits(&b));
    let e_on: f64 = a.iter().map(|&v| (v as f64).powi(2)).sum();
    let e_off: f64 = b.iter().map(|&v| (v as f64).powi(2)).sum();
    println!("bandpass-as-wavelet energy ratio on/off at 30 deg: {:.4}", e_on / e_off);
    c.filters.keep_ricker = true;
    let a = stack(&c, 30.0);
    let b = stack(&with_stretch(c.clone(), false), 30.0);
    assert_ne!(bits(&a), bits(&b));
}
