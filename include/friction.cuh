#pragma once

#include "types.cuh"
#include "eos.cuh"

namespace hydro3fd {

// ============================================================================
// Relativistic 3-Fluid Inter-Fluid Friction (Ivanov-Russkikh-Toneev style)
// ============================================================================
// Governing source terms for the 3 fluids (p = projectile, t = target, f = fireball):
//   d_mu T_p^{mu nu} = -F_p^nu + F_{fp}^nu
//   d_mu T_t^{mu nu} = -F_t^nu + F_{ft}^nu
//   d_mu T_f^{mu nu} = +F_p^nu + F_t^nu - F_{fp}^nu - F_{ft}^nu
//
// Exact 4-momentum conservation:
//   S_p^nu + S_t^nu + S_f^nu == 0  (to machine precision, even after limiting!)
//
// Energy-regime physics:
//  - Low energy (FRIB, HADES: sqrt(s_NN) ~ 1.9 - 2.6 GeV):
//      Strong elastic/quasi-elastic NN stopping (sigma_P ~ 30-40 mb),
//      small fireball radiation (sigma_E ~ 0 below pion threshold).
//  - Intermediate energy (GSI/FAIR, RHIC BES: sqrt(s_NN) ~ 3 - 20 GeV):
//      Both strong baryon stopping and growing inelastic fireball production.
//  - High energy (RHIC top, LHC: sqrt(s_NN) ~ 62 - 5020 GeV):
//      Partial transparency (sigma_P decreases with sqrt(s)), strong mid-rapidity
//      fireball creation (sigma_E active), QGP friction modification factor.

namespace friction {

struct FourVec {
    Real t, x, y, z;
};

HD inline FourVec make_u(const PrimState& p) {
    return FourVec{p.gamma, p.gamma * p.vx, p.gamma * p.vy, p.gamma * p.vz};
}

HD inline Real dot_minkowski(const FourVec& a, const FourVec& b) {
    return a.t * b.t - (a.x * b.x + a.y * b.y + a.z * b.z);
}

// Effective NN momentum-transfer (stopping) and inelastic-radiation cross sections [fm^2]
HD inline void cross_sections_pt(Real sqrt_s_pt, Real w_qgp, Real qgp_suppression,
                                 Real& sigma_P_fm2, Real& sigma_E_fm2) {
    // Threshold for NN collisions: sqrt_s_0 = 2 * m_N
    const Real s_excess = fmax(sqrt_s_pt - 2.0 * M_NUCLEON, Real(0.0));

    // Stopping cross section sigma_P [mb]:
    // Large (~32 mb) at FRIB/HADES, smoothly transitions to ~6 mb at RHIC/LHC
    const Real sigma_P_mb = 6.0 + 28.0 / (1.0 + 0.18 * s_excess * s_excess);

    // Fireball radiation cross section sigma_E [mb]:
    // Turns on smoothly above inelastic pion threshold (s_excess > m_pi)
    Real sigma_E_mb = 0.0;
    if (s_excess > M_PION) {
        const Real x = (s_excess - M_PION) / 1.5;
        sigma_E_mb = 12.0 * (x * x) / (1.0 + x * x);
    }

    // QGP phase modification (smooth interpolation via QGP fraction w_qgp)
    const Real qgp_mod = (1.0 - w_qgp) + w_qgp * qgp_suppression;

    sigma_P_fm2 = sigma_P_mb * MB_TO_FM2 * qgp_mod;
    sigma_E_fm2 = sigma_E_mb * MB_TO_FM2 * qgp_mod;
}

// Effective baryon-fireball drag cross section [fm^2]
HD inline Real cross_section_fb(Real sqrt_s_fb, Real w_qgp, Real qgp_suppression) {
    const Real sigma_mb = 15.0 / (1.0 + 0.02 * fmax(sqrt_s_fb - M_NUCLEON, Real(0.0)));
    const Real qgp_mod = (1.0 - w_qgp) + w_qgp * qgp_suppression;
    return sigma_mb * MB_TO_FM2 * qgp_mod;
}

// Compute exact 4-momentum-conserving source terms S_alpha = d(T_alpha^{0 mu})/dt
// with pairwise stability limiting so dt * S never creates unphysical states.
HD inline void compute_sources(const PrimState& p, const PrimState& t, const PrimState& f,
                               const ConsState& cp, const ConsState& ct, const ConsState& cf,
                               const FrictionParams& fp, EosType eos_type, Real dt,
                               ConsState& Sp, ConsState& St, ConsState& Sf) {
    Sp = ConsState::zero();
    St = ConsState::zero();
    Sf = ConsState::zero();

    if (!fp.enabled) return;

    const Real eps_tot = p.eps + t.eps + f.eps;
    const Real n_tot   = p.n + t.n + f.n;
    const Real w_qgp   = (eos_type == EOS_CROSSOVER_QGP)
                         ? eos::qgp_fraction(eps_tot, n_tot)
                         : ((eos_type == EOS_IDEAL_QGP) ? Real(1.0) : Real(0.0));

    // Scalar densities
    const Real rho_p = (p.n > N_VAC) ? p.n : Real(0.0);
    const Real rho_t = (t.n > N_VAC) ? t.n : Real(0.0);
    const Real rho_f = (f.eps > EPS_VAC) ? (f.eps / fp.m_eff_fb) : Real(0.0);

    const FourVec up = make_u(p);
    const FourVec ut = make_u(t);
    const FourVec uf = make_u(f);

    // ------------------------------------------------------------------------
    // 1. Projectile-Target (p-t) Friction & Fireball Radiation
    // ------------------------------------------------------------------------
    if (rho_p > N_VAC && rho_t > N_VAC && cp.E > EPS_VAC && ct.E > EPS_VAC) {
        const Real g_rel = fmax(dot_minkowski(up, ut), Real(1.0));
        const Real v_rel_g_rel = sqrt(fmax(g_rel * g_rel - 1.0, Real(0.0)));

        if (v_rel_g_rel > Real(1.0e-8)) {
            const Real sqrt_s_pt = M_NUCLEON * sqrt(2.0 * (1.0 + g_rel));
            Real sig_P, sig_E;
            cross_sections_pt(sqrt_s_pt, w_qgp, fp.qgp_suppression, sig_P, sig_E);

            const Real prefactor = fp.scale_pt * 0.5 * M_NUCLEON * rho_p * rho_t * v_rel_g_rel;
            const Real xi_P = prefactor * sig_P;
            const Real xi_E = prefactor * sig_E;

            // F_p^nu = xi_P (u_p^nu - u_t^nu) + xi_E (u_p^nu + u_t^nu)
            // F_t^nu = xi_P (u_t^nu - u_p^nu) + xi_E (u_p^nu + u_t^nu)
            // Note: F_p + F_t = 2 * xi_E * (u_p + u_t) -> strictly timelike into fireball!
            FourVec Fp{
                xi_P * (up.t - ut.t) + xi_E * (up.t + ut.t),
                xi_P * (up.x - ut.x) + xi_E * (up.x + ut.x),
                xi_P * (up.y - ut.y) + xi_E * (up.y + ut.y),
                xi_P * (up.z - ut.z) + xi_E * (up.z + ut.z)
            };
            FourVec Ft{
                xi_P * (ut.t - up.t) + xi_E * (up.t + ut.t),
                xi_P * (ut.x - up.x) + xi_E * (up.x + ut.x),
                xi_P * (ut.y - up.y) + xi_E * (up.y + ut.y),
                xi_P * (ut.z - up.z) + xi_E * (up.z + ut.z)
            };

            // Pairwise stability limiter (preserves exact conservation!)
            Real lim = 1.0;
            const Real max_dp = fp.max_frac_step * cp.E;
            const Real max_dt = fp.max_frac_step * ct.E;
            const Real mag_Fp = fabs(Fp.t) + sqrt(Fp.x * Fp.x + Fp.y * Fp.y + Fp.z * Fp.z);
            const Real mag_Ft = fabs(Ft.t) + sqrt(Ft.x * Ft.x + Ft.y * Ft.y + Ft.z * Ft.z);

            if (dt * mag_Fp > max_dp && mag_Fp > 0.0) {
                lim = fmin(lim, max_dp / (dt * mag_Fp));
            }
            if (dt * mag_Ft > max_dt && mag_Ft > 0.0) {
                lim = fmin(lim, max_dt / (dt * mag_Ft));
            }

            Sp.E  -= lim * Fp.t;  Sp.Mx -= lim * Fp.x;  Sp.My -= lim * Fp.y;  Sp.Mz -= lim * Fp.z;
            St.E  -= lim * Ft.t;  St.Mx -= lim * Ft.x;  St.My -= lim * Ft.y;  St.Mz -= lim * Ft.z;
            Sf.E  += lim * (Fp.t + Ft.t);
            Sf.Mx += lim * (Fp.x + Ft.x);
            Sf.My += lim * (Fp.y + Ft.y);
            Sf.Mz += lim * (Fp.z + Ft.z);
        }
    }

    // ------------------------------------------------------------------------
    // 2. Baryon-Fireball (f-p and f-t) Drag
    // ------------------------------------------------------------------------
    auto add_fb_drag = [&](const FourVec& ua, Real rho_a, const ConsState& ca, ConsState& Sa) {
        if (rho_a <= N_VAC || rho_f <= N_VAC || ca.E <= EPS_VAC || cf.E <= EPS_VAC) return;
        const Real g_rel = fmax(dot_minkowski(uf, ua), Real(1.0));
        const Real v_rel_g_rel = sqrt(fmax(g_rel * g_rel - 1.0, Real(0.0)));
        if (v_rel_g_rel <= Real(1.0e-8)) return;

        const Real sqrt_s_fa = sqrt(M_NUCLEON * M_NUCLEON + fp.m_eff_fb * fp.m_eff_fb
                                    + 2.0 * M_NUCLEON * fp.m_eff_fb * g_rel);
        const Real sig_fb = cross_section_fb(sqrt_s_fa, w_qgp, fp.qgp_suppression);
        const Real xi_fb  = fp.scale_fb * 0.5 * fp.m_eff_fb * rho_a * rho_f * v_rel_g_rel * sig_fb;

        // F_{fa}^nu = xi_fb * (u_f^nu - u_a^nu)
        // Added to Sa (+F_{fa}), subtracted from Sf (-F_{fa})
        FourVec Ffa{
            xi_fb * (uf.t - ua.t),
            xi_fb * (uf.x - ua.x),
            xi_fb * (uf.y - ua.y),
            xi_fb * (uf.z - ua.z)
        };

        Real lim = 1.0;
        const Real mag_F = fabs(Ffa.t) + sqrt(Ffa.x * Ffa.x + Ffa.y * Ffa.y + Ffa.z * Ffa.z);
        const Real max_da = fp.max_frac_step * ca.E;
        const Real max_df = fp.max_frac_step * cf.E;
        if (dt * mag_F > max_da && mag_F > 0.0) lim = fmin(lim, max_da / (dt * mag_F));
        if (dt * mag_F > max_df && mag_F > 0.0) lim = fmin(lim, max_df / (dt * mag_F));

        Sa.E  += lim * Ffa.t;  Sa.Mx += lim * Ffa.x;  Sa.My += lim * Ffa.y;  Sa.Mz += lim * Ffa.z;
        Sf.E  -= lim * Ffa.t;  Sf.Mx -= lim * Ffa.x;  Sf.My -= lim * Ffa.y;  Sf.Mz -= lim * Ffa.z;
    };

    add_fb_drag(up, rho_p, cp, Sp);
    add_fb_drag(ut, rho_t, ct, St);
}

} // namespace friction
} // namespace hydro3fd
