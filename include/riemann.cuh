#pragma once

#include "types.cuh"
#include "eos.cuh"
#include "c2p.cuh"

namespace hydro3fd {

// ============================================================================
// High-Resolution Shock-Capturing (HRSC) Relativistic Riemann Solver
// ============================================================================
// - MUSCL-TVD piecewise-linear reconstruction (Minmod or MC limiter)
// - HLLE (Harten-Lax-van Leer-Einfeldt) relativistic approximate Riemann solver
// - Exact relativistic characteristic wave speeds lambda_pm(v, cs^2)

namespace riemann {

HD inline Real minmod(Real a, Real b) {
    if (a * b <= 0.0) return 0.0;
    return (fabs(a) < fabs(b)) ? a : b;
}

HD inline Real mc_limiter(Real a, Real b) {
    if (a * b <= 0.0) return 0.0;
    const Real c = Real(0.5) * (a + b);
    const Real m = (fabs(a) < fabs(b)) ? (Real(2.0) * a) : (Real(2.0) * b);
    return (fabs(c) < fabs(m)) ? c : m;
}

HD inline Real limit_slope(Real dm, Real dp, LimiterType lim) {
    return (lim == LIMITER_MC) ? mc_limiter(dm, dp) : minmod(dm, dp);
}

// Reconstruct left/right interface primitive states from 4-point stencil (p_m1, p_0, p_p1, p_p2)
// Interface is between cell 0 and cell +1.
HD inline void reconstruct_interface(const PrimState& pm1, const PrimState& p0,
                                     const PrimState& pp1, const PrimState& pp2,
                                     LimiterType lim, EosType eos_type,
                                     PrimState& pL, PrimState& pR) {
    auto recon_var = [&](Real vm1, Real v0, Real vp1, Real vp2, Real& vL, Real& vR) {
        const Real s0  = limit_slope(v0 - vm1, vp1 - v0, lim);
        const Real sp1 = limit_slope(vp1 - v0, vp2 - vp1, lim);
        vL = v0  + Real(0.5) * s0;
        vR = vp1 - Real(0.5) * sp1;
    };

    recon_var(pm1.n,   p0.n,   pp1.n,   pp2.n,   pL.n,   pR.n);
    recon_var(pm1.eps, p0.eps, pp1.eps, pp2.eps, pL.eps, pR.eps);
    recon_var(pm1.vx,  p0.vx,  pp1.vx,  pp2.vx,  pL.vx,  pR.vx);
    recon_var(pm1.vy,  p0.vy,  pp1.vy,  pp2.vy,  pL.vy,  pR.vy);
    recon_var(pm1.vz,  p0.vz,  pp1.vz,  pp2.vz,  pL.vz,  pR.vz);

    auto finalize = [&](PrimState& p) {
        p.n   = fmax(p.n, Real(0.0));
        p.eps = fmax(p.eps, Real(0.0));
        const Real v2 = p.vx * p.vx + p.vy * p.vy + p.vz * p.vz;
        if (v2 > V_MAX_SQ) {
            const Real sc = sqrt(V_MAX_SQ / v2);
            p.vx *= sc; p.vy *= sc; p.vz *= sc;
            p.gamma = 1.0 / sqrt(Real(1.0) - V_MAX_SQ);
        } else {
            p.gamma = 1.0 / sqrt(Real(1.0) - v2);
        }
        p.P = eos::pressure(p.eps, p.n, eos_type);
    };

    finalize(pL);
    finalize(pR);
}

// Physical relativistic flux F^dir(U) for dir = 0 (x), 1 (y), 2 (z)
HD inline ConsState physical_flux(const PrimState& p, const ConsState& c, int dir) {
    const Real vn = (dir == 0) ? p.vx : ((dir == 1) ? p.vy : p.vz);
    ConsState F;
    F.N  = c.N * vn;
    F.E  = (dir == 0) ? c.Mx : ((dir == 1) ? c.My : c.Mz); // T^{i0} = T^{0i} = M_i
    F.Mx = c.Mx * vn + ((dir == 0) ? p.P : Real(0.0));
    F.My = c.My * vn + ((dir == 1) ? p.P : Real(0.0));
    F.Mz = c.Mz * vn + ((dir == 2) ? p.P : Real(0.0));
    return F;
}

// Relativistic characteristic wave speeds along axis dir
HD inline void wave_speeds(const PrimState& p, EosType eos_type, int dir,
                           Real& lam_minus, Real& lam_plus) {
    if (p.eps <= EPS_VAC && p.n <= N_VAC) {
        lam_minus = -1.0;
        lam_plus  =  1.0;
        return;
    }
    const Real vn = (dir == 0) ? p.vx : ((dir == 1) ? p.vy : p.vz);
    const Real v2 = clamp_val(p.vx * p.vx + p.vy * p.vy + p.vz * p.vz, Real(0.0), V_MAX_SQ);
    const Real cs2 = eos::sound_speed_sq(p.eps, p.n, eos_type);

    const Real denom = 1.0 - v2 * cs2;
    const Real disc  = fmax(cs2 * (1.0 - v2) * (1.0 - v2 * cs2 - vn * vn * (1.0 - cs2)), Real(0.0));
    const Real root  = sqrt(disc);

    lam_minus = clamp_val((vn * (1.0 - cs2) - root) / denom, Real(-1.0), Real(1.0));
    lam_plus  = clamp_val((vn * (1.0 - cs2) + root) / denom, Real(-1.0), Real(1.0));
}

// HLLE numerical flux across interface (pL, pR)
HD inline ConsState hlle_flux(const PrimState& pL, const PrimState& pR,
                              EosType eos_type, int dir) {
    if (pL.eps <= EPS_VAC && pR.eps <= EPS_VAC && pL.n <= N_VAC && pR.n <= N_VAC) {
        return ConsState::zero();
    }

    const ConsState UL = c2p::prim_to_cons(pL);
    const ConsState UR = c2p::prim_to_cons(pR);
    const ConsState FL = physical_flux(pL, UL, dir);
    const ConsState FR = physical_flux(pR, UR, dir);

    Real lL_m, lL_p, lR_m, lR_p;
    wave_speeds(pL, eos_type, dir, lL_m, lL_p);
    wave_speeds(pR, eos_type, dir, lR_m, lR_p);

    const Real sL = fmin(Real(0.0), fmin(lL_m, lR_m));
    const Real sR = fmax(Real(0.0), fmax(lL_p, lR_p));

    if (sL >= 0.0) return FL;
    if (sR <= 0.0) return FR;

    const Real inv_ds = 1.0 / (sR - sL);
    ConsState F;
    F.N  = (sR * FL.N  - sL * FR.N  + sL * sR * (UR.N  - UL.N))  * inv_ds;
    F.E  = (sR * FL.E  - sL * FR.E  + sL * sR * (UR.E  - UL.E))  * inv_ds;
    F.Mx = (sR * FL.Mx - sL * FR.Mx + sL * sR * (UR.Mx - UL.Mx)) * inv_ds;
    F.My = (sR * FL.My - sL * FR.My + sL * sR * (UR.My - UL.My)) * inv_ds;
    F.Mz = (sR * FL.Mz - sL * FR.Mz + sL * sR * (UR.Mz - UL.Mz)) * inv_ds;
    return F;
}

} // namespace riemann
} // namespace hydro3fd
