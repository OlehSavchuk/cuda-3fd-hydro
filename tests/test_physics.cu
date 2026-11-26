#include "solver.cuh"
#include "eos.cuh"
#include "c2p.cuh"
#include "friction.cuh"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace hydro3fd;

static void check(bool cond, const char* msg) {
    if (!cond) {
        fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(EXIT_FAILURE);
    }
}

// Test 1: EoS thermodynamic consistency & strict causality across FRIB -> LHC densities
static void test_eos() {
    printf("[TEST 1] EoS causality & saturation properties...\n");
    Real eps_c, P_c, dPdN;
    eos::nuclear_cold_matter(N0_SAT, eps_c, P_c, dPdN);
    check(fabs(P_c) < 1.0e-12, "Cold nuclear pressure must vanish at saturation n0");
    check(fabs(eps_c / N0_SAT - (M_NUCLEON - 0.016)) < 1.0e-6, "Binding energy at n0 must be -16 MeV");

    for (EosType et : {EOS_IDEAL_QGP, EOS_HADRONIC_MF, EOS_CROSSOVER_QGP}) {
        for (Real n : {0.0, 0.08, 0.16, 0.5, 1.5}) {
            for (Real eps : {0.05, 0.2, 0.8, 2.5, 50.0, 500.0}) {
                Real P = eos::pressure(eps, n, et);
                Real cs2 = eos::sound_speed_sq(eps, n, et);
                check(P >= 0.0 && P <= eps, "Pressure must satisfy 0 <= P <= eps");
                check(cs2 >= 0.0 && cs2 < 1.0, "Sound speed must be causal (0 <= cs^2 < 1)");
            }
        }
    }
    printf("  -> PASS\n");
}

// Test 2: Conservative-to-Primitive round-trip accuracy from v=0 up to LHC gamma ~ 1500
static void test_c2p() {
    printf("[TEST 2] Relativistic C2P round-trip (FRIB v=0.2 -> LHC gamma=1500)...\n");
    const Real gammas[] = {1.0, 1.05, 1.5, 10.0, 106.5, 1500.0};
    for (EosType et : {EOS_IDEAL_QGP, EOS_HADRONIC_MF, EOS_CROSSOVER_QGP}) {
        for (Real g : gammas) {
            Real vz = sqrt(1.0 - 1.0 / (g * g));
            PrimState orig;
            orig.n     = (g > 500.0) ? 0.16 : 0.32;
            orig.eps   = (g > 500.0) ? 10.0 : 0.65;
            orig.P     = eos::pressure(orig.eps, orig.n, et);
            orig.vx    = 0.0;
            orig.vy    = 0.0;
            orig.vz    = vz;
            orig.gamma = g;

            ConsState c = c2p::prim_to_cons(orig);
            PrimState rec;
            bool ok = c2p::cons_to_prim(c, et, rec);
            check(ok, "C2P failed to converge");

            Real rel_eps = fabs(rec.eps - orig.eps) / fmax(orig.eps, 1.0e-12);
            Real rel_n   = fabs(rec.n   - orig.n)   / fmax(orig.n,   1.0e-12);
            Real rel_vz  = fabs(rec.vz  - orig.vz);
            check(rel_eps < 1.0e-6, "C2P eps recovery error too large");
            check(rel_n   < 1.0e-6, "C2P baryon density recovery error too large");
            check(rel_vz  < 1.0e-8, "C2P velocity recovery error too large");
        }
    }
    printf("  -> PASS\n");
}

// Test 3: Inter-fluid friction exact 4-momentum conservation & physical stopping/fireball creation
static void test_friction() {
    printf("[TEST 3] Inter-fluid friction exact 4-momentum conservation...\n");
    FrictionParams fp;
    for (Real g : {1.2, 2.5, 10.0, 100.0}) {
        Real v = sqrt(1.0 - 1.0 / (g * g));
        PrimState p{0.16, 0.15, 0.01, 0.0, 0.0, +v, g};
        PrimState t{0.16, 0.15, 0.01, 0.0, 0.0, -v, g};
        PrimState f{0.0,  0.50, 0.16, 0.0, 0.0, 0.05, 1.0 / sqrt(1.0 - 0.0025)};

        ConsState cp = c2p::prim_to_cons(p);
        ConsState ct = c2p::prim_to_cons(t);
        ConsState cf = c2p::prim_to_cons(f);

        ConsState Sp, St, Sf;
        friction::compute_sources(p, t, f, cp, ct, cf, fp, EOS_CROSSOVER_QGP, 0.05, Sp, St, Sf);

        Real sumE  = fabs(Sp.E  + St.E  + Sf.E);
        Real sumMx = fabs(Sp.Mx + St.Mx + Sf.Mx);
        Real sumMy = fabs(Sp.My + St.My + Sf.My);
        Real sumMz = fabs(Sp.Mz + St.Mz + Sf.Mz);
        Real scale = fmax(cp.E + ct.E + cf.E, 1.0);

        check(sumE  < 1.0e-12 * scale, "Total energy not conserved by friction");
        check(sumMx < 1.0e-12 * scale, "Total Px not conserved by friction");
        check(sumMy < 1.0e-12 * scale, "Total Py not conserved by friction");
        check(sumMz < 1.0e-12 * scale, "Total Pz not conserved by friction");
        check(Sp.Mz < 0.0 && St.Mz > 0.0, "Projectile must decelerate and target must decelerate");
    }
    printf("  -> PASS\n");
}

// Test 4: 1D Relativistic Shock Tube (conservation + monotonic shock propagation)
static void test_shock_tube() {
    printf("[TEST 4] 1D Relativistic Riemann Shock Tube (HLLE + MUSCL)...\n");
    SimConfig cfg;
    cfg.grid = {1, 1, 120, 1.0, 1.0, 0.1, -0.5, -0.5, -6.0};
    cfg.eos_type = EOS_IDEAL_QGP;
    cfg.friction.enabled = false;
    cfg.cfl = 0.35;

    MultiFluidSolver solver(cfg);
    solver.init_shock_tube_z(10.0, 1.0, 1.0, 0.1);

    Diagnostics d0 = solver.compute_diagnostics();
    for (int s = 0; s < 40; ++s) solver.step();
    Diagnostics d1 = solver.compute_diagnostics();

    std::vector<Real> n, eps, P, vz;
    solver.download_fluid_prim(FLUID_PROJ, n, eps, P, vz);

    // Check shock developed positive velocity at z > 0 and no NaNs
    bool has_pos_v = false;
    for (int k = 0; k < cfg.grid.nz; ++k) {
        check(std::isfinite(eps[k]) && eps[k] >= 0.0, "Shock tube produced non-finite or negative eps");
        check(fabs(vz[k]) < 1.0, "Shock tube violated causality |v| < 1");
        if (cfg.grid.z(k) > 0.2 && vz[k] > 0.2) has_pos_v = true;
    }
    check(has_pos_v, "Shock wave did not propagate to z > 0");
    // Before wave hits boundary, total energy is conserved
    Real rel_E = fabs(d1.total_energy - d0.total_energy) / d0.total_energy;
    check(rel_E < 1.0e-3, "Shock tube energy conservation violated");
    printf("  -> PASS (rel dE = %.2e)\n", rel_E);
}

// Test 5: Full 3+1D Multi-Fluid Collision Conservation (Low-E HADES + High-E RHIC)
static void test_3d_collisions() {
    printf("[TEST 5] 3+1D 3FD collisions: HADES (2.42 GeV) & RHIC (200 GeV)...\n");

    // 5a: Low-energy HADES Au+Au
    {
        SimConfig cfg = make_preset_config("hades");
        cfg.grid = {24, 24, 36, 1.0, 1.0, 0.8, -12.0, -12.0, -14.4};
        cfg.max_steps = 15;
        cfg.diag_interval = 0;
        cfg.output_interval = 0;

        MultiFluidSolver solver(cfg);
        solver.init_collision();
        Diagnostics d0 = solver.compute_diagnostics();
        for (int s = 0; s < 15; ++s) solver.step();
        Diagnostics d1 = solver.compute_diagnostics();

        Real rel_B = fabs(d1.total_baryon - d0.total_baryon) / d0.total_baryon;
        Real rel_E = fabs(d1.total_energy - d0.total_energy) / d0.total_energy;
        printf("  HADES: B0=%.1f -> B1=%.1f (dB=%.2e), E0=%.1f -> E1=%.1f (dE=%.2e), max(n/n0)=%.2f\n",
               d0.total_baryon, d1.total_baryon, rel_B, d0.total_energy, d1.total_energy, rel_E, d1.max_n_over_n0);
        check(rel_B < 1.0e-4, "HADES total baryon number not conserved");
        check(rel_E < 1.0e-4, "HADES total energy not conserved");
        check(fabs(d1.total_Pz) < 1.0e-3 * d0.total_energy, "HADES CM Pz symmetry broken");
        check(d1.max_n_over_n0 > 1.1, "HADES compression did not occur");
    }

    // 5b: High-energy RHIC Au+Au (sqrt(s_NN) = 200 GeV, gamma_cm = 106.5)
    {
        SimConfig cfg = make_preset_config("rhic");
        cfg.grid = {20, 20, 36, 1.0, 1.0, 0.08, -10.0, -10.0, -1.44};
        cfg.max_steps = 20;
        cfg.diag_interval = 0;
        cfg.output_interval = 0;

        MultiFluidSolver solver(cfg);
        solver.init_collision();
        Diagnostics d0 = solver.compute_diagnostics();
        for (int s = 0; s < 20; ++s) solver.step();
        Diagnostics d1 = solver.compute_diagnostics();

        Real rel_B = fabs(d1.total_baryon - d0.total_baryon) / d0.total_baryon;
        Real rel_E = fabs(d1.total_energy - d0.total_energy) / d0.total_energy;
        printf("  RHIC : B0=%.1f -> B1=%.1f (dB=%.2e), E0=%.1f -> E1=%.1f (dE=%.2e), E_fb/E=%.2f%%\n",
               d0.total_baryon, d1.total_baryon, rel_B, d0.total_energy, d1.total_energy, rel_E,
               100.0 * d1.fireball_fraction);
        check(rel_B < 1.0e-4, "RHIC total baryon number not conserved");
        check(rel_E < 1.0e-4, "RHIC total energy not conserved");
        check(d1.energy_fireball > 0.0, "RHIC fireball was not created by inter-fluid friction");
    }
    printf("  -> PASS\n");
}

// Test 6: Continuous Freeze-Out (CFO) exact conservation & spectra
static void test_continuous_freezeout() {
    printf("[TEST 6] Continuous Freeze-Out (exact B+E+P conservation & spectra)...\n");
    SimConfig cfg = make_preset_config("gsi");
    cfg.grid = {24, 24, 40, 1.0, 1.0, 0.5, -12.0, -12.0, -10.0};
    cfg.freezeout.enabled = true;
    cfg.freezeout.eps_fo  = 0.30;
    cfg.freezeout.gamma_0 = 0.60;
    cfg.max_steps = 20;
    cfg.diag_interval = 0;
    cfg.output_interval = 0;

    MultiFluidSolver solver(cfg);
    solver.init_collision();
    Diagnostics d0 = solver.compute_diagnostics();

    for (int s = 0; s < 20; ++s) solver.step();
    Diagnostics d1 = solver.compute_diagnostics();
    FreezeoutAccum fo = solver.get_freezeout_accum();

    const Real B_all = d1.total_baryon + d1.fo_baryon;
    const Real E_all = d1.total_energy + d1.fo_energy;
    const Real Pz_all = d1.total_Pz + d1.fo_Pz;
    const Real rel_B = fabs(B_all - d0.total_baryon) / d0.total_baryon;
    const Real rel_E = fabs(E_all - d0.total_energy) / d0.total_energy;

    // Verify integral of dE/dy matches E_fo
    const Real dy = (2.0 * cfg.freezeout.y_max) / CFO_NY_BINS;
    Real int_dE = 0.0;
    for (int b = 0; b < CFO_NY_BINS; ++b) int_dE += fo.dE_dy[b] * dy;

    printf("  GSI+CFO: B_all=%.1f (dB=%.2e), E_all=%.1f (dE=%.2e), E_fo/E=%.2f%%, int(dE/dy)=%.1f\n",
           B_all, rel_B, E_all, rel_E, 100.0 * d1.fo_fraction, int_dE);

    check(d1.fo_energy > 0.0, "CFO did not emit any decoupled energy");
    check(rel_B < 1.0e-4, "CFO + hydro total baryon number not conserved");
    check(rel_E < 1.0e-4, "CFO + hydro total energy not conserved");
    check(fabs(Pz_all) < 1.0e-3 * d0.total_energy, "CFO + hydro CM Pz symmetry broken");
    check(fabs(int_dE - fo.E_fo) / fmax(fo.E_fo, 1.0) < 0.05, "dE/dy integral inconsistent with E_fo");
    printf("  -> PASS\n");
}

int main() {
    test_eos();
    test_c2p();
    test_friction();
    test_shock_tube();
    test_3d_collisions();
    test_continuous_freezeout();
    printf("\nALL 6 PHYSICS & NUMERICAL VERIFICATION TESTS PASSED!\n");
    return 0;
}
