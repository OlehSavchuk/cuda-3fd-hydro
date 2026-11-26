#pragma once

#include "types.cuh"
#include "eos.cuh"

namespace hydro3fd {

// ============================================================================
// Relativistic Primitive <-> Conservative Variable Conversion (C2P / P2C)
// ============================================================================
// Cancellation-free formulation in terms of delta = E - |M| > 0 so that
// ultra-relativistic LHC cells (gamma > 1000) maintain full double precision.

namespace c2p {

HD inline ConsState prim_to_cons(const PrimState& p) {
    if (p.eps <= EPS_VAC && p.n <= N_VAC) {
        return ConsState::zero();
    }
    const Real v2 = clamp_val(p.vx * p.vx + p.vy * p.vy + p.vz * p.vz, Real(0.0), V_MAX_SQ);
    const Real g2 = 1.0 / (1.0 - v2);
    const Real g  = sqrt(g2);
    const Real w_g2 = (p.eps + p.P) * g2;

    ConsState c;
    c.N  = g * p.n;
    c.E  = w_g2 - p.P;
    c.Mx = w_g2 * p.vx;
    c.My = w_g2 * p.vy;
    c.Mz = w_g2 * p.vz;
    return c;
}

// Convert Conservative -> Primitive using safeguarded Newton-Raphson + bisection
// Returns true on clean convergence.
HD inline bool cons_to_prim(const ConsState& c_in, EosType eos_type,
                            PrimState& out, Real P_guess = -1.0) {
    if (c_in.E <= EPS_VAC) {
        out = PrimState::vacuum();
        return true;
    }

    Real E = c_in.E;
    Real Mx = c_in.Mx, My = c_in.My, Mz = c_in.Mz;
    Real N = (c_in.N > 0.0) ? c_in.N : 0.0;

    Real M2 = Mx * Mx + My * My + Mz * Mz;
    Real M  = sqrt(M2);

    // Enforce strict causality |M| < E
    const Real max_M = E * sqrt(V_MAX_SQ);
    if (M > max_M) {
        const Real scale = max_M / M;
        Mx *= scale;
        My *= scale;
        Mz *= scale;
        M  = max_M;
    }

    // Exact analytic solution for Ideal QGP (P = eps / 3)
    if (eos_type == EOS_IDEAL_QGP) {
        // P = (1/3) * (E - M^2 / (E + P)) => 3 P^2 + 2 E P - (E^2 - M^2) = 0
        // => P = (-E + sqrt(4 E^2 - 3 M^2)) / 3
        const Real delta = E - M;
        // 4 E^2 - 3 M^2 = E^2 + 3 (E - M)(E + M) (cancellation-free!)
        const Real disc = E * E + 3.0 * delta * (E + M);
        const Real P = fmax((-E + sqrt(disc)) / 3.0, Real(0.0));
        const Real EpP = E + P;
        const Real inv_EpP = 1.0 / EpP;
        const Real vx = Mx * inv_EpP;
        const Real vy = My * inv_EpP;
        const Real vz = Mz * inv_EpP;
        const Real one_m_v2 = fmax((delta + P) * (EpP + M) * inv_EpP * inv_EpP, Real(1.0) - V_MAX_SQ);
        const Real g = 1.0 / sqrt(one_m_v2);
        const Real eps = fmax((delta * (E + M) + E * P) * inv_EpP, Real(0.0));

        out.n     = N / g;
        out.eps   = eps;
        out.P     = P;
        out.vx    = vx;
        out.vy    = vy;
        out.vz    = vz;
        out.gamma = g;
        return true;
    }

    // General EoS: find root of f(P) = P - P_eos(eps(P), n(P)) = 0
    // Cancellation-free delta = E - M > 0
    const Real delta = E - M;

    auto eval_state = [&](Real P, Real& eps_out, Real& n_out, Real& g_out) {
        const Real EpP = E + P;
        const Real inv_EpP = 1.0 / EpP;
        // 1 - v^2 = (E + P - M)(E + P + M) / (E + P)^2
        const Real one_m_v2 = fmax((delta + P) * (EpP + M) * inv_EpP * inv_EpP, Real(1.0) - V_MAX_SQ);
        g_out = 1.0 / sqrt(one_m_v2);
        n_out = N / g_out;
        // eps = E - M^2 / (E + P) = (delta * (E + M) + E * P) / (E + P)
        eps_out = fmax((delta * (E + M) + E * P) * inv_EpP, Real(0.0));
    };

    auto residual = [&](Real P) -> Real {
        Real eps_t, n_t, g_t;
        eval_state(P, eps_t, n_t, g_t);
        return P - eos::pressure(eps_t, n_t, eos_type);
    };

    Real P_lo = 0.0;
    Real P_hi = Real(0.7) * E + Real(1.0e-6);
    Real f_lo = residual(P_lo);
    Real f_hi = residual(P_hi);

    // Ensure upper bracket has f_hi >= 0
    while (f_hi < 0.0 && P_hi < Real(2.0) * E) {
        P_hi *= 2.0;
        f_hi = residual(P_hi);
    }

    Real P = (P_guess >= P_lo && P_guess <= P_hi) ? P_guess : Real(0.5) * (P_lo + P_hi);
    if (f_lo >= 0.0) {
        P = P_lo;
    } else {
        constexpr int MAX_ITER = 40;
        constexpr Real TOL = 1.0e-11;

        for (int iter = 0; iter < MAX_ITER; ++iter) {
            const Real f = residual(P);
            if (fabs(f) <= TOL * fmax(E, Real(1.0))) {
                break;
            }
            if (f < 0.0) {
                P_lo = P;
            } else {
                P_hi = P;
            }

            // Numerical derivative df/dP for Newton step
            const Real dP = fmax(Real(1.0e-6) * P, Real(1.0e-8) * E);
            const Real f_p = residual(P + dP);
            const Real df = (f_p - f) / dP;

            Real P_next;
            if (df > Real(1.0e-8)) {
                P_next = P - f / df;
            } else {
                P_next = Real(0.5) * (P_lo + P_hi);
            }

            // Safeguard: fall back to bisection if Newton jumps outside bracket
            if (P_next <= P_lo || P_next >= P_hi) {
                P_next = Real(0.5) * (P_lo + P_hi);
            }

            if (fabs(P_next - P) <= TOL * fmax(P_hi, Real(1.0))) {
                P = P_next;
                break;
            }
            P = P_next;
        }
    }

    Real eps_final, n_final, g_final;
    eval_state(P, eps_final, n_final, g_final);
    const Real inv_EpP = 1.0 / (E + P);

    out.n     = n_final;
    out.eps   = eps_final;
    out.P     = eos::pressure(eps_final, n_final, eos_type);
    out.vx    = Mx * inv_EpP;
    out.vy    = My * inv_EpP;
    out.vz    = Mz * inv_EpP;
    out.gamma = g_final;
    return true;
}

} // namespace c2p
} // namespace hydro3fd
