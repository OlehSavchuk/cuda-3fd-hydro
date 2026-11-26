#pragma once

#include "types.cuh"
#include "eos.cuh"
#include <cmath>
#include <string>

namespace hydro3fd {

// ============================================================================
// Nucleus Geometry & Experiment Presets (FRIB, HADES, GSI/FAIR, RHIC, LHC)
// ============================================================================

struct NucleusParams {
    int  A;         // Mass number
    Real R0;        // Woods-Saxon radius [fm]
    Real a;         // Surface diffuseness [fm]
    Real rho0;      // Central baryon density [fm^-3]
    Real x_center;  // Initial transverse center x [fm]
    Real y_center;  // Initial transverse center y [fm]
    Real z_center;  // Initial longitudinal center z [fm]
    Real vz;        // CM-frame longitudinal velocity [c]
    Real gamma;     // CM-frame Lorentz factor
};

// Compute Woods-Saxon nuclear radius R0 = 1.12 * A^(1/3) - 0.86 * A^(-1/3) [fm]
HD inline Real woods_saxon_radius(int A) {
    const Real A13 = cbrt(static_cast<Real>(A));
    return 1.12 * A13 - 0.86 / A13;
}

// Compute CM-frame gamma and velocity from sqrt(s_NN) [GeV]
HD inline void cm_kinematics_from_sqrts(Real sqrts_nn, Real& gamma_cm, Real& v_cm) {
    gamma_cm = fmax(sqrts_nn / (2.0 * M_NUCLEON), Real(1.0001));
    v_cm = sqrt(fmax(1.0 - 1.0 / (gamma_cm * gamma_cm), Real(0.0)));
}

// Convert fixed-target lab kinetic energy E_kin_lab [AGeV] to sqrt(s_NN) [GeV]
inline Real sqrts_from_elab_kin(Real E_kin_lab_AGeV) {
    return sqrt(2.0 * M_NUCLEON * (2.0 * M_NUCLEON + E_kin_lab_AGeV));
}

// Evaluate Lorentz-contracted Woods-Saxon rest-frame baryon density n(x, y, z)
HD inline Real eval_woods_saxon(Real x, Real y, Real z, const NucleusParams& nuc) {
    const Real dx = x - nuc.x_center;
    const Real dy = y - nuc.y_center;
    // Longitudinal coordinate in nucleus rest frame is Lorentz-stretched by gamma
    const Real dz_rest = (z - nuc.z_center) * nuc.gamma;
    const Real r = sqrt(dx * dx + dy * dy + dz_rest * dz_rest);
    const Real arg = (r - nuc.R0) / nuc.a;
    if (arg > 35.0) return 0.0;
    const Real n = nuc.rho0 / (1.0 + exp(arg));
    return (n > N_VAC) ? n : Real(0.0);
}

// Build NucleusParams for projectile (+z) and target (-z)
inline void make_colliding_nuclei(const SimConfig& cfg, NucleusParams& proj, NucleusParams& targ) {
    Real gamma_cm, v_cm;
    cm_kinematics_from_sqrts(cfg.sqrts_nn, gamma_cm, v_cm);

    const Real R_p = woods_saxon_radius(cfg.A_proj);
    const Real R_t = woods_saxon_radius(cfg.A_targ);

    // Contracted longitudinal half-thicknesses + small initial separation buffer
    const Real dz_sep = (R_p + R_t) / gamma_cm + 2.0 * cfg.grid.dz;

    proj.A        = cfg.A_proj;
    proj.R0       = R_p;
    proj.a        = cfg.ws_a;
    proj.rho0     = N0_SAT;
    proj.x_center = -0.5 * cfg.impact_b;
    proj.y_center = 0.0;
    proj.z_center = -0.5 * dz_sep; // Starts at z < 0, moving +z
    proj.vz       = +v_cm;
    proj.gamma    = gamma_cm;

    targ.A        = cfg.A_targ;
    targ.R0       = R_t;
    targ.a        = cfg.ws_a;
    targ.rho0     = N0_SAT;
    targ.x_center = +0.5 * cfg.impact_b;
    targ.y_center = 0.0;
    targ.z_center = +0.5 * dz_sep; // Starts at z > 0, moving -z
    targ.vz       = -v_cm;
    targ.gamma    = gamma_cm;
}

// Configure ready-to-run experiment presets spanning FRIB -> LHC
inline SimConfig make_preset_config(const std::string& name) {
    SimConfig cfg;
    cfg.preset_name = name;

    if (name == "frib") {
        // FRIB: Sn+Sn (A=124) at E_lab = 0.2 AGeV (sqrt(s_NN) ~ 1.97 GeV)
        cfg.A_proj      = 124;
        cfg.A_targ      = 124;
        cfg.sqrts_nn    = sqrts_from_elab_kin(0.20);
        cfg.impact_b    = 2.0;
        cfg.eos_type    = EOS_HADRONIC_MF;
        cfg.grid        = {48, 48, 48, 0.5, 0.5, 0.5, -12.0, -12.0, -12.0};
        cfg.t_max       = 35.0;
        cfg.max_steps   = 250;
        cfg.cfl         = 0.35;
        cfg.freezeout.eps_fo   = 0.16;
        cfg.freezeout.d_eps_fo = 0.03;
        cfg.freezeout.y_max    = 1.2;
    } else if (name == "hades") {
        // HADES (GSI): Au+Au at E_lab = 1.23 AGeV (sqrt(s_NN) = 2.42 GeV)
        cfg.A_proj      = 197;
        cfg.A_targ      = 197;
        cfg.sqrts_nn    = 2.42;
        cfg.impact_b    = 2.0;
        cfg.eos_type    = EOS_HADRONIC_MF;
        cfg.grid        = {48, 48, 56, 0.5, 0.5, 0.45, -12.0, -12.0, -12.6};
        cfg.t_max       = 25.0;
        cfg.max_steps   = 220;
        cfg.cfl         = 0.35;
        cfg.freezeout.eps_fo   = 0.18;
        cfg.freezeout.d_eps_fo = 0.04;
        cfg.freezeout.y_max    = 1.8;
    } else if (name == "gsi" || name == "fair" || name == "cbm") {
        // GSI / FAIR CBM: Au+Au at E_lab = 10 AGeV (sqrt(s_NN) = 4.54 GeV)
        cfg.A_proj      = 197;
        cfg.A_targ      = 197;
        cfg.sqrts_nn    = sqrts_from_elab_kin(10.0);
        cfg.impact_b    = 3.0;
        cfg.eos_type    = EOS_CROSSOVER_QGP;
        cfg.grid        = {48, 48, 64, 0.5, 0.5, 0.30, -12.0, -12.0, -9.6};
        cfg.t_max       = 18.0;
        cfg.max_steps   = 250;
        cfg.cfl         = 0.35;
        cfg.freezeout.eps_fo   = 0.25;
        cfg.freezeout.d_eps_fo = 0.05;
        cfg.freezeout.y_max    = 2.8;
    } else if (name == "rhic-bes") {
        // RHIC Beam Energy Scan: Au+Au at sqrt(s_NN) = 19.6 GeV
        cfg.A_proj      = 197;
        cfg.A_targ      = 197;
        cfg.sqrts_nn    = 19.6;
        cfg.impact_b    = 4.0;
        cfg.eos_type    = EOS_CROSSOVER_QGP;
        cfg.grid        = {48, 48, 80, 0.5, 0.5, 0.15, -12.0, -12.0, -6.0};
        cfg.t_max       = 12.0;
        cfg.max_steps   = 300;
        cfg.cfl         = 0.30;
        cfg.freezeout.eps_fo   = 0.30;
        cfg.freezeout.d_eps_fo = 0.06;
        cfg.freezeout.y_max    = 4.5;
    } else if (name == "rhic") {
        // Top RHIC: Au+Au at sqrt(s_NN) = 200 GeV (gamma_cm ~ 106.5)
        cfg.A_proj      = 197;
        cfg.A_targ      = 197;
        cfg.sqrts_nn    = 200.0;
        cfg.impact_b    = 4.0;
        cfg.eos_type    = EOS_CROSSOVER_QGP;
        // Fine dz to resolve Lorentz-contracted nuclei (R/gamma ~ 0.06 fm)
        cfg.grid        = {48, 48, 96, 0.5, 0.5, 0.04, -12.0, -12.0, -1.92};
        cfg.t_max       = 5.0;
        cfg.max_steps   = 400;
        cfg.cfl         = 0.25;
        cfg.freezeout.eps_fo   = 0.35;
        cfg.freezeout.d_eps_fo = 0.08;
        cfg.freezeout.y_max    = 6.5;
    } else if (name == "lhc") {
        // LHC: Pb+Pb at sqrt(s_NN) = 2760 GeV (gamma_cm ~ 1470)
        cfg.A_proj      = 208;
        cfg.A_targ      = 208;
        cfg.sqrts_nn    = 2760.0;
        cfg.impact_b    = 4.0;
        cfg.eos_type    = EOS_CROSSOVER_QGP;
        // Very fine dz to resolve ultra-contracted pancakes (R/gamma ~ 0.0045 fm)
        cfg.grid        = {48, 48, 96, 0.5, 0.5, 0.004, -12.0, -12.0, -0.192};
        cfg.t_max       = 0.8;
        cfg.max_steps   = 500;
        cfg.cfl         = 0.25;
        cfg.freezeout.eps_fo   = 0.40;
        cfg.freezeout.d_eps_fo = 0.10;
        cfg.freezeout.y_max    = 9.0;
    }
    return cfg;
}

} // namespace hydro3fd
