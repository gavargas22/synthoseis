//! NMO stretch (roadmap item 8a, spec "attenuation (constant Q) and NMO
//! stretch" §1.4–1.5).
//!
//! An angle stack is built from traces recorded at an offset and corrected
//! to zero offset. The correction stretches the wavelet by `S = 1 / cos θ`
//! at incidence angle θ (Dunkin & Levin 1973, eqs. 5–7; Vermeer, citing
//! Levin 1998). Synthoseis uses one θ at every interface of a stack, so S is
//! the same at every sample: stretch is a stationary, per-angle change of
//! the wavelet, `w_θ(t) = w(t / S)` (peak-preserving), whose spectrum is
//! `S·W(S·f)`.

/// NMO stretch factor `S = 1 / cos θ` at incidence angle `angle_deg`.
pub fn nmo_stretch_factor(angle_deg: f64) -> f64 {
    1.0 / angle_deg.to_radians().cos()
}

/// Largest incidence angle (degrees) whose stretch `S − 1` is at most
/// `stretch_max`: `θ_max = arccos(1 / (1 + s_max))` (Yilmaz 2001 §3.1).
pub fn stretch_angle_limit_deg(stretch_max: f64) -> f64 {
    (1.0 / (1.0 + stretch_max)).acos().to_degrees()
}

/// Peak-preserving stretched Ricker: `ricker(peak_hz · cos θ, dt, 1)`, which
/// is `w(t / S)` up to the integer rounding of the wavelet half-length.
pub fn stretched_ricker(peak_hz: f64, angle_deg: f64, dt_ms: f64) -> Vec<f64> {
    super::wavelets::ricker(peak_hz * angle_deg.to_radians().cos(), dt_ms, 1)
}

/// `true` when the stretch `S − 1` at `angle_deg` exceeds `stretch_max`.
/// The comparison is made on the stretch itself with a tiny tolerance so
/// that `s_max = 1.0` accepts exactly 60°.
pub fn stretch_exceeds_limit(angle_deg: f64, stretch_max: f64) -> bool {
    let s = nmo_stretch_factor(angle_deg.abs());
    !s.is_finite() || s - 1.0 > stretch_max + 1e-12
}
