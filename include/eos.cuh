#pragma once

#include "types.cuh"

namespace hydro3fd {

// ============================================================================
// Unified Relativistic Equation of State (EoS)
// ============================================================================
// Supports:
//  1) EOS_IDEAL_QGP     : P = eps / 3
//  2) EOS_HADRONIC_MF   : Skyrme-like nuclear mean-field (K = 240 MeV,
//                         E_bind = -16 MeV at n0 = 0.16 fm^-3) + relativistic
//                         thermal hadron gas (ideal for FRIB, HADES, GSI).
//  3) EOS_CROSSOVER_QGP : Smooth QCD crossover from nuclear mean-field hadron
//                         matter to bag-like / lattice-inspired QGP
//                         (suitable from FRIB/HADES through RHIC BES to LHC).
//
// All routines are __host__ __device__ and strictly causal (0 <= cs^2 < 1).

namespace eos {

// Cold nuclear matter energy density [GeV/fm^3] and pressure [GeV/fm^3]
// Parameterization: e_c(u) = alpha * u + beta * u^gamma_sk, u = n / n0
// With gamma_sk = 5/3: K = 240 MeV, e_c(1) = -0.016 GeV, P_cold(1) = 0,
// and asymptotic P_cold / eps_cold -> 2/3 < 1 (strictly causal for all n!).
HD inline void nuclear_cold_matter(Real n, Real& eps_cold, Real& P_cold, Real& dPdN_cold) {
    if (n <= N_VAC) {
        eps_cold = 0.0;
        P_cold = 0.0;
        dPdN_cold = 0.0;
        return;
    }
    constexpr Real gamma_sk = 5.0 / 3.0;
    constexpr Real beta_sk  = 0.024;   // GeV
    constexpr Real alpha_sk = -0.040;  // GeV

    const Real u = n / N0_SAT;
    const Real u_gm1 = pow(u, gamma_sk - 1.0);
    const Real u_g   = u_gm1 * u;

    const Real e_per_b = M_NUCLEON + alpha_sk * u + beta_sk * u_g;
    eps_cold = n * e_per_b;

    // P_cold = n^2 d(e_per_b)/dn = N0_SAT * u^2 * (alpha_sk + beta_sk * gamma_sk * u^(gamma_sk-1))
    const Real P_raw = N0_SAT * u * u * (alpha_sk + beta_sk * gamma_sk * u_gm1);

    // Clamp negative spinodal pressure below n0 to 0 for Riemann stability
    if (P_raw > 0.0) {
        P_cold = P_raw;
        dPdN_cold = u * (2.0 * alpha_sk + beta_sk * gamma_sk * (gamma_sk + 1.0) * u_gm1);
    } else {
        P_cold = 0.0;
        dPdN_cold = 0.0;
    }
}

// Hadronic mean-field + thermal hadron gas EoS
HD inline Real pressure_hadronic(Real eps, Real n) {
    if (eps <= EPS_VAC) return 0.0;
    Real eps_cold, P_cold, dPdN_cold;
    nuclear_cold_matter(n, eps_cold, P_cold, dPdN_cold);

    // Thermal energy density above cold nuclear matter
    const Real eps_th = (eps > eps_cold) ? (eps - eps_cold) : 0.0;
    // Effective thermal adiabatic index: ~1/3 for relativistic pion/hadron gas
    constexpr Real gamma_th = 1.0 / 3.0;
    const Real P = P_cold + gamma_th * eps_th;
    return clamp_val(P, 0.0, Real(0.66) * eps);
}

// QGP EoS (Bag / lattice-inspired crossover asymptote)
HD inline Real pressure_qgp(Real eps) {
    if (eps <= EPS_VAC) return 0.0;
    // Bag constant B_eff ~ 0.18 GeV/fm^3 (softens around eps ~ 0.7 - 1.2 GeV/fm^3)
    constexpr Real B_eff = 0.18;
    const Real P_bag = (eps - 4.0 * B_eff) / 3.0;
    // Smooth positive floor so crossover never produces negative P
    return (P_bag > Real(0.05) * eps) ? P_bag : Real(0.05) * eps;
}

// Smooth switching weight w in [0, 1] from hadronic matter to QGP
HD inline Real qgp_fraction(Real eps, Real n) {
    // Transition energy density slightly shifted by baryon density
    const Real eps_c = 1.0 + 0.15 * (n / N0_SAT);
    constexpr Real d_eps = 0.45;
    return Real(0.5) * (1.0 + tanh((eps - eps_c) / d_eps));
}

// Unified Pressure P(eps, n)
HD inline Real pressure(Real eps, Real n, EosType eos_type) {
    if (eps <= EPS_VAC) return 0.0;
    switch (eos_type) {
        case EOS_IDEAL_QGP:
            return eps / 3.0;
        case EOS_HADRONIC_MF:
            return pressure_hadronic(eps, n);
        case EOS_CROSSOVER_QGP:
        default: {
            const Real w = qgp_fraction(eps, n);
            const Real P_h = pressure_hadronic(eps, n);
            const Real P_q = pressure_qgp(eps);
            const Real P = (1.0 - w) * P_h + w * P_q;
            return clamp_val(P, 0.0, Real(0.66) * eps);
        }
    }
}

// Adiabatic sound speed squared c_s^2 = (dP/deps)_n + (n/(eps+P))*(dP/dn)_eps
// Computed via safe centered finite differences for unified analytic EoS.
HD inline Real sound_speed_sq(Real eps, Real n, EosType eos_type) {
    if (eps <= EPS_VAC) return 0.0;
    if (eos_type == EOS_IDEAL_QGP) return 1.0 / 3.0;

    const Real P0 = pressure(eps, n, eos_type);
    const Real d_eps = fmax(Real(1.0e-5) * eps, Real(1.0e-7));
    const Real P_ep = pressure(eps + d_eps, n, eos_type);
    const Real P_em = pressure(fmax(eps - d_eps, EPS_VAC), n, eos_type);
    const Real dP_deps = (P_ep - P_em) / (eps + d_eps - fmax(eps - d_eps, EPS_VAC));

    Real dP_dn = 0.0;
    if (n > N_VAC) {
        const Real d_n = fmax(Real(1.0e-5) * n, Real(1.0e-8));
        const Real P_np = pressure(eps, n + d_n, eos_type);
        const Real P_nm = pressure(eps, fmax(n - d_n, Real(0.0)), eos_type);
        dP_dn = (P_np - P_nm) / (n + d_n - fmax(n - d_n, Real(0.0)));
    }

    const Real denom = fmax(eps + P0, EPS_VAC);
    const Real cs2 = dP_deps + (n / denom) * dP_dn;
    return clamp_val(cs2, Real(1.0e-4), Real(0.95));
}

// Effective temperature estimate T [GeV] (for diagnostics / freeze-out)
HD inline Real temperature_estimate(Real eps, Real n, EosType eos_type) {
    if (eps <= EPS_VAC) return 0.0;
    if (eos_type == EOS_IDEAL_QGP) {
        // eps = (pi^2 / 30) * g_qgp * T^4 / (hbar*c)^3, g_qgp ~ 37 (Nf=2) or 47.5 (Nf=3)
        constexpr Real g_qgp = 42.0;
        const Real coeff = (3.14159265358979323846 * 3.14159265358979323846 / 30.0) * g_qgp
                           / (HBAR_C * HBAR_C * HBAR_C);
        return pow(eps / coeff, 0.25);
    }
    Real eps_cold, P_cold, dPdN;
    nuclear_cold_matter(n, eps_cold, P_cold, dPdN);
    const Real eps_th = fmax(eps - eps_cold, Real(0.0));
    const Real w = (eos_type == EOS_CROSSOVER_QGP) ? qgp_fraction(eps, n) : Real(0.0);
    const Real g_eff = (1.0 - w) * 15.0 + w * 42.0;
    const Real coeff = (3.14159265358979323846 * 3.14159265358979323846 / 30.0) * g_eff
                       / (HBAR_C * HBAR_C * HBAR_C);
    return pow(eps_th / coeff, 0.25);
}

} // namespace eos
} // namespace hydro3fd
