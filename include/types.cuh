#pragma once

#include "cuda_compat.cuh"
#include <string>

namespace hydro3fd {

// ============================================================================
// Fluid Indices (3-Fluid Hydrodynamics: Projectile, Target, Fireball)
// ============================================================================
enum FluidId : int {
    FLUID_PROJ     = 0,  // Projectile baryon-rich fluid (p)
    FLUID_TARG     = 1,  // Target baryon-rich fluid (t)
    FLUID_FIREBALL = 2,  // Created net-baryon-free / thermal fireball fluid (f)
    NUM_FLUIDS     = 3
};

// ============================================================================
// Equation of State Selection
// ============================================================================
enum EosType : int {
    EOS_IDEAL_QGP     = 0, // P = eps / 3 (ultrarelativistic benchmark / LHC high-T)
    EOS_HADRONIC_MF   = 1, // Nuclear Skyrme mean-field (K=240 MeV) + thermal hadron gas (FRIB/HADES)
    EOS_CROSSOVER_QGP = 2  // Unified crossover: nuclear mean-field -> QCD crossover -> QGP (all energies)
};

// ============================================================================
// Slope Limiter Selection for MUSCL-TVD Reconstruction
// ============================================================================
enum LimiterType : int {
    LIMITER_MINMOD = 0, // Most diffusive, rock-solid for extreme LHC shocks
    LIMITER_MC     = 1  // Monotonized Central: sharper shocks, second-order accurate
};

// ============================================================================
// 3+1D Cartesian Grid Descriptor
// ============================================================================
struct Grid3D {
    int nx, ny, nz;
    Real dx, dy, dz;
    Real x_min, y_min, z_min;

    HD inline int num_cells() const { return nx * ny * nz; }

    HD inline int idx(int i, int j, int k) const {
        return (k * ny + j) * nx + i;
    }

    HD inline Real x(int i) const { return x_min + (i + Real(0.5)) * dx; }
    HD inline Real y(int j) const { return y_min + (j + Real(0.5)) * dy; }
    HD inline Real z(int k) const { return z_min + (k + Real(0.5)) * dz; }

    HD inline Real cell_volume() const { return dx * dy * dz; }
};

// ============================================================================
// Primitive & Conservative States for a Single Fluid at One Cell
// ============================================================================
struct PrimState {
    Real n;           // Local rest-frame baryon density [fm^-3]
    Real eps;         // Local rest-frame energy density [GeV/fm^3]
    Real P;           // Pressure [GeV/fm^3]
    Real vx, vy, vz;  // 3-velocity [c]
    Real gamma;       // Lorentz factor

    HD inline static PrimState vacuum() {
        return PrimState{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0};
    }
};

struct ConsState {
    Real N;           // Lab-frame baryon density: gamma * n [fm^-3]
    Real E;           // Lab-frame energy density: T^{00} [GeV/fm^3]
    Real Mx, My, Mz;  // Lab-frame momentum density: T^{0i} [GeV/fm^3]

    HD inline static ConsState zero() {
        return ConsState{0.0, 0.0, 0.0, 0.0, 0.0};
    }
};

// ============================================================================
// Structure-of-Arrays (SoA) Device/Host Buffer for One Fluid
// ============================================================================
// Coalesced memory layout across CUDA warps.
struct FluidSoA {
    // Conserved variables
    Real* N;
    Real* E;
    Real* Mx;
    Real* My;
    Real* Mz;

    // Primitive variables
    Real* n;
    Real* eps;
    Real* P;
    Real* vx;
    Real* vy;
    Real* vz;
    Real* gamma;

    HD inline ConsState load_cons(int id) const {
        return ConsState{N[id], E[id], Mx[id], My[id], Mz[id]};
    }

    HD inline void store_cons(int id, const ConsState& c) const {
        N[id]  = c.N;
        E[id]  = c.E;
        Mx[id] = c.Mx;
        My[id] = c.My;
        Mz[id] = c.Mz;
    }

    HD inline PrimState load_prim(int id) const {
        return PrimState{n[id], eps[id], P[id], vx[id], vy[id], vz[id], gamma[id]};
    }

    HD inline void store_prim(int id, const PrimState& p) const {
        n[id]     = p.n;
        eps[id]   = p.eps;
        P[id]     = p.P;
        vx[id]    = p.vx;
        vy[id]    = p.vy;
        vz[id]    = p.vz;
        gamma[id] = p.gamma;
    }
};

// ============================================================================
// Inter-Fluid Friction Configuration
// ============================================================================
struct FrictionParams {
    bool enabled         = true;
    Real scale_pt        = 1.0;   // Global multiplier for p-t stopping/radiation
    Real scale_fb        = 1.0;   // Global multiplier for fireball-baryon drag
    Real qgp_suppression = 0.65;  // Friction modification in QGP phase
    Real m_eff_fb        = 0.5;   // Effective mass scale [GeV] for fireball scalar density
    Real max_frac_step   = 0.45;  // Stability cap: max fraction of fluid energy/momentum exchanged per step
};

// ============================================================================
// Continuous Freeze-Out Configuration & Histogram Constants
// ============================================================================
constexpr int CFO_NY_BINS  = 60;
constexpr int CFO_NUT_BINS = 40;

struct FreezeoutParams {
    bool enabled      = false;  // Enable continuous freeze-out (--cfo)
    Real eps_fo       = 0.25;   // Midpoint freeze-out energy density [GeV/fm^3]
    Real d_eps_fo     = 0.06;   // Smooth transition width [GeV/fm^3]
    Real gamma_0      = 0.50;   // Asymptotic escape rate 1/tau_fo [fm^-1]
    Real eps_th_min   = 0.005;  // Thermal excitation threshold [GeV/fm^3]
    Real y_max        = 4.0;    // Max rapidity for dN/dy histograms (auto-scaled)
    Real uT_max       = 4.0;    // Max transverse four-velocity u_T = gamma*v_T
};

// Cumulative decoupled observables & spectra (GPU-reducible)
struct FreezeoutAccum {
    Real B_fo;
    Real E_fo;
    Real Px_fo, Py_fo, Pz_fo;
    Real t_weighted_E;          // sum(t * dE) -> <t_fo> = t_weighted_E / E_fo
    Real rT_weighted_E;         // sum(r_T * dE) -> <rT_fo> = rT_weighted_E / E_fo

    // Rapidity histograms over [-y_max, +y_max]
    Real dB_dy[CFO_NY_BINS];
    Real dE_dy[CFO_NY_BINS];
    Real v1_num_y[CFO_NY_BINS]; // sum(dE * cos(phi))
    Real v2_num_y[CFO_NY_BINS]; // sum(dE * cos(2*phi))
    Real flow_den_y[CFO_NY_BINS];

    // Transverse 4-velocity histograms over [0, uT_max]
    Real dB_duT[CFO_NUT_BINS];
    Real dE_duT[CFO_NUT_BINS];
};

// ============================================================================
// Simulation Configuration & Physics Parameters
// ============================================================================
struct SimConfig {
    // Experiment / Collision parameters
    std::string preset_name = "hades";
    int A_proj              = 197;    // Projectile mass number (Au=197, Pb=208, Sn=124)
    int A_targ              = 197;    // Target mass number
    Real sqrts_nn           = 2.42;   // CM energy per nucleon pair sqrt(s_NN) [GeV]
    Real impact_b           = 2.0;    // Impact parameter b [fm]
    Real ws_a               = 0.535;  // Woods-Saxon diffuseness [fm]

    // Grid & Time integration
    Grid3D grid             = {48, 48, 64, 0.5, 0.5, 0.5, -12.0, -12.0, -16.0};
    Real cfl                = 0.35;
    Real t_max              = 20.0;   // Max evolution time [fm/c]
    int  max_steps          = 200;
    int  diag_interval      = 10;
    int  output_interval    = 50;

    // Physics models
    EosType     eos_type    = EOS_CROSSOVER_QGP;
    LimiterType limiter     = LIMITER_MINMOD;
    FrictionParams  friction;
    FreezeoutParams freezeout;

    // Output directory
    std::string out_dir     = "output";
};

// ============================================================================
// Global Diagnostics Snapshot
// ============================================================================
struct Diagnostics {
    Real time;
    Real total_baryon;      // Active hydro baryon number
    Real baryon_proj;
    Real baryon_targ;
    Real total_energy;      // Active hydro energy
    Real energy_proj;
    Real energy_targ;
    Real energy_fireball;
    Real total_Px, total_Py, total_Pz;
    Real max_n_over_n0;
    Real max_eps;
    Real max_gamma;
    Real fireball_fraction;

    // Continuous freeze-out tallies (decoupled matter)
    Real fo_baryon;
    Real fo_energy;
    Real fo_Px, fo_Py, fo_Pz;
    Real fo_fraction;       // E_fo / (E_hydro + E_fo)
};

} // namespace hydro3fd
