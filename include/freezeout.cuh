#pragma once

#include "types.cuh"
#include "eos.cuh"

namespace hydro3fd {

// ============================================================================
// Continuous (Gradual) Freeze-Out Module (CFO)
// ============================================================================
// Replaces a sharp freeze-out hypersurface with a smooth, space-time-distributed
// decoupling of fluid elements into free-streaming particles:
//
//   dU_alpha / dt = -(Gamma_esc / gamma_alpha) * U_alpha   (exact exponential step)
//
// where the local rest-frame escape rate is:
//   Gamma_esc(eps_tot, eps_th) = gamma_0 * f_fo(eps_tot) * g_th(eps_th)
//
//   - f_fo(eps_tot) = 1 / (1 + exp((eps_tot - eps_fo) / d_eps_fo))
//       Turns on smoothly as total energy density drops below eps_fo.
//   - g_th(eps_th)  = eps_th^2 / (eps_th^2 + eps_th_min^2)
//       Prevents cold, uncollided spectator nuclei (eps_th = 0) from freezing
//       out prior to impact, while allowing heated/compressed matter and the
//       created fireball to decouple continuously as they expand and cool.
//
// Exact conservation:
//   U_hydro(t+dt) + U_emitted(t+dt) == U_hydro(t)  to machine precision!

constexpr int CFO_HEADER_GUARD_PLACEHOLDER = 0;

namespace freezeout {

// Local rest-frame escape rate Gamma_esc [fm^-1]
HD inline Real escape_rate(Real eps_tot, Real eps_fluid, Real n_fluid,
                           EosType eos_type, const FreezeoutParams& fp) {
    if (!fp.enabled || eps_fluid <= EPS_VAC) return 0.0;

    // Thermal energy density above cold nuclear matter
    Real eps_th = eps_fluid;
    if (n_fluid > N_VAC && eos_type != EOS_IDEAL_QGP) {
        Real eps_cold, P_cold, dPdN;
        eos::nuclear_cold_matter(n_fluid, eps_cold, P_cold, dPdN);
        eps_th = fmax(eps_fluid - eps_cold, Real(0.0));
    }

    // Excitation gate: cold uncollided nuclei (eps_th ~ 0) do not freeze out
    const Real eth2 = eps_th * eps_th;
    const Real eth02 = fp.eps_th_min * fp.eps_th_min;
    const Real g_th = eth2 / (eth2 + eth02);
    if (g_th < Real(1.0e-6)) return 0.0;

    // Smooth energy-density switching function f_fo(eps_tot)
    const Real arg = clamp_val((eps_tot - fp.eps_fo) / fmax(fp.d_eps_fo, Real(1.0e-4)),
                               Real(-35.0), Real(35.0));
    const Real f_fo = 1.0 / (1.0 + exp(arg));

    return fp.gamma_0 * f_fo * g_th;
}

// Fraction of a fluid cell that decouples during lab timestep dt (exact exponential)
HD inline Real decouple_fraction(Real eps_tot, const PrimState& p,
                                 EosType eos_type, const FreezeoutParams& fp, Real dt) {
    const Real rate = escape_rate(eps_tot, p.eps, p.n, eos_type, fp);
    if (rate <= 0.0) return 0.0;
    // Lorentz time dilation: d(tau) = dt / gamma
    const Real x = (rate / fmax(p.gamma, Real(1.0))) * dt;
    return -expm1(-x); // Accurate 1 - exp(-x) even for small x
}

} // namespace freezeout
} // namespace hydro3fd
