#include "solver.cuh"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <sys/stat.h>

namespace hydro3fd {

static void alloc_array(Real*& ptr, int n) {
#ifdef __CUDACC__
    CUDA_CHECK(cudaMalloc(&ptr, static_cast<size_t>(n) * sizeof(Real)));
    CUDA_CHECK(cudaMemset(ptr, 0, static_cast<size_t>(n) * sizeof(Real)));
#else
    ptr = new Real[n]();
#endif
}

static void free_array(Real*& ptr) {
    if (!ptr) return;
#ifdef __CUDACC__
    CUDA_CHECK(cudaFree(ptr));
#else
    delete[] ptr;
#endif
    ptr = nullptr;
}

static void copy_d2h(Real* dst, const Real* src, int n) {
#ifdef __CUDACC__
    CUDA_CHECK(cudaMemcpy(dst, src, static_cast<size_t>(n) * sizeof(Real), cudaMemcpyDeviceToHost));
#else
    std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(Real));
#endif
}

MultiFluidSolver::MultiFluidSolver(const SimConfig& cfg) : cfg_(cfg) {
    allocate_buffers();
}

MultiFluidSolver::~MultiFluidSolver() {
    free_buffers();
}

void MultiFluidSolver::alloc_soa(FluidSoA& soa, int n) {
    alloc_array(soa.N, n);
    alloc_array(soa.E, n);
    alloc_array(soa.Mx, n);
    alloc_array(soa.My, n);
    alloc_array(soa.Mz, n);
    alloc_array(soa.n, n);
    alloc_array(soa.eps, n);
    alloc_array(soa.P, n);
    alloc_array(soa.vx, n);
    alloc_array(soa.vy, n);
    alloc_array(soa.vz, n);
    alloc_array(soa.gamma, n);
}

void MultiFluidSolver::free_soa(FluidSoA& soa) {
    free_array(soa.N);
    free_array(soa.E);
    free_array(soa.Mx);
    free_array(soa.My);
    free_array(soa.Mz);
    free_array(soa.n);
    free_array(soa.eps);
    free_array(soa.P);
    free_array(soa.vx);
    free_array(soa.vy);
    free_array(soa.vz);
    free_array(soa.gamma);
}

void MultiFluidSolver::alloc_cons_only(FluidSoA& soa, int n) {
    soa = FluidSoA{};
    alloc_array(soa.N, n);
    alloc_array(soa.E, n);
    alloc_array(soa.Mx, n);
    alloc_array(soa.My, n);
    alloc_array(soa.Mz, n);
}

void MultiFluidSolver::free_cons_only(FluidSoA& soa) {
    free_array(soa.N);
    free_array(soa.E);
    free_array(soa.Mx);
    free_array(soa.My);
    free_array(soa.Mz);
}

void MultiFluidSolver::allocate_buffers() {
    const int n = cfg_.grid.num_cells();
    for (int f = 0; f < NUM_FLUIDS; ++f) {
        alloc_soa(fluids_[f], n);
        alloc_soa(stage_[f], n);
        alloc_cons_only(rhs_[f], n);
    }
#ifdef __CUDACC__
    CUDA_CHECK(cudaMalloc(&fo_accum_, sizeof(FreezeoutAccum)));
    CUDA_CHECK(cudaMemset(fo_accum_, 0, sizeof(FreezeoutAccum)));
#else
    fo_accum_ = new FreezeoutAccum{};
#endif
}

void MultiFluidSolver::free_buffers() {
    for (int f = 0; f < NUM_FLUIDS; ++f) {
        free_soa(fluids_[f]);
        free_soa(stage_[f]);
        free_cons_only(rhs_[f]);
    }
    if (fo_accum_) {
#ifdef __CUDACC__
        CUDA_CHECK(cudaFree(fo_accum_));
#else
        delete fo_accum_;
#endif
        fo_accum_ = nullptr;
    }
}

static void zero_fo_accum(FreezeoutAccum* acc) {
    if (!acc) return;
#ifdef __CUDACC__
    CUDA_CHECK(cudaMemset(acc, 0, sizeof(FreezeoutAccum)));
#else
    std::memset(acc, 0, sizeof(FreezeoutAccum));
#endif
}

void MultiFluidSolver::init_collision() {
    NucleusParams proj, targ;
    make_colliding_nuclei(cfg_, proj, targ);
    launch_init_collision(cfg_.grid, proj, targ, cfg_.eos_type, fluids_);
    zero_fo_accum(fo_accum_);
    time_ = 0.0;
    step_ = 0;
}

void MultiFluidSolver::init_shock_tube_z(Real epsL, Real nL, Real epsR, Real nR) {
    launch_init_shock_tube_z(cfg_.grid, epsL, nL, epsR, nR, cfg_.eos_type,
                             fluids_[0], fluids_[1], fluids_[2]);
    zero_fo_accum(fo_accum_);
    time_ = 0.0;
    step_ = 0;
}

Real MultiFluidSolver::step() {
    // Relativistic CFL condition (c = 1 is upper bound on wave speed)
    Real d_min = 1.0e30;
    if (cfg_.grid.nx > 4) d_min = fmin(d_min, cfg_.grid.dx);
    if (cfg_.grid.ny > 4) d_min = fmin(d_min, cfg_.grid.dy);
    if (cfg_.grid.nz > 4) d_min = fmin(d_min, cfg_.grid.dz);
    const Real dt = cfg_.cfl * d_min;

    // SSP-RK2 Stage 1: U* = U^n + dt * RHS(U^n)
    launch_compute_rhs(cfg_.grid, cfg_.eos_type, cfg_.limiter, cfg_.friction, dt, fluids_, rhs_);
    launch_rk2_stage1(cfg_.grid, cfg_.eos_type, dt, fluids_, rhs_, stage_);

    // SSP-RK2 Stage 2: U^{n+1} = 0.5 * U^n + 0.5 * (U* + dt * RHS(U*))
    launch_compute_rhs(cfg_.grid, cfg_.eos_type, cfg_.limiter, cfg_.friction, dt, stage_, rhs_);
    launch_rk2_stage2(cfg_.grid, cfg_.eos_type, dt, fluids_, stage_, rhs_);

    time_ += dt;
    step_ += 1;

    // Continuous Freeze-Out (exact exponential decoupling of heated/expanding cells)
    if (cfg_.freezeout.enabled) {
        launch_continuous_freezeout(cfg_.grid, cfg_.eos_type, cfg_.freezeout,
                                    time_, dt, fluids_, fo_accum_);
    }

    return dt;
}

Diagnostics MultiFluidSolver::compute_diagnostics() const {
    return launch_diagnostics(cfg_.grid, time_, fluids_, fo_accum_);
}

FreezeoutAccum MultiFluidSolver::get_freezeout_accum() const {
    FreezeoutAccum h{};
    if (!fo_accum_) return h;
#ifdef __CUDACC__
    CUDA_CHECK(cudaMemcpy(&h, fo_accum_, sizeof(FreezeoutAccum), cudaMemcpyDeviceToHost));
#else
    h = *fo_accum_;
#endif
    return h;
}

void MultiFluidSolver::write_freezeout_spectra_csv(const std::string& filepath) const {
    const FreezeoutAccum h = get_freezeout_accum();
    std::ofstream ofs(filepath);
    if (!ofs) return;

    const Real dy = (2.0 * cfg_.freezeout.y_max) / CFO_NY_BINS;
    ofs << "# Continuous Freeze-Out Rapidity Spectra & Anisotropic Flow\n";
    ofs << "# B_fo=" << h.B_fo << ", E_fo=" << h.E_fo
        << ", mean_t_fo=" << (h.E_fo > 0.0 ? h.t_weighted_E / h.E_fo : 0.0)
        << ", mean_rT_fo=" << (h.E_fo > 0.0 ? h.rT_weighted_E / h.E_fo : 0.0) << "\n";
    ofs << "y,dB_dy,dE_dy,v1,v2\n";
    ofs << std::scientific << std::setprecision(6);
    for (int b = 0; b < CFO_NY_BINS; ++b) {
        const Real y_mid = -cfg_.freezeout.y_max + (b + Real(0.5)) * dy;
        const Real v1 = (h.flow_den_y[b] > 0.0) ? (h.v1_num_y[b] / h.flow_den_y[b]) : 0.0;
        const Real v2 = (h.flow_den_y[b] > 0.0) ? (h.v2_num_y[b] / h.flow_den_y[b]) : 0.0;
        ofs << y_mid << "," << h.dB_dy[b] << "," << h.dE_dy[b] << "," << v1 << "," << v2 << "\n";
    }
}

void MultiFluidSolver::download_fluid_prim(int fluid_id, std::vector<Real>& n_out,
                                           std::vector<Real>& eps_out, std::vector<Real>& P_out,
                                           std::vector<Real>& vz_out) const {
    const int n = cfg_.grid.num_cells();
    n_out.resize(n);
    eps_out.resize(n);
    P_out.resize(n);
    vz_out.resize(n);
    copy_d2h(n_out.data(), fluids_[fluid_id].n, n);
    copy_d2h(eps_out.data(), fluids_[fluid_id].eps, n);
    copy_d2h(P_out.data(), fluids_[fluid_id].P, n);
    copy_d2h(vz_out.data(), fluids_[fluid_id].vz, n);
}

void MultiFluidSolver::write_xz_slice_csv(const std::string& filepath) const {
    const int n = cfg_.grid.num_cells();
    std::vector<Real> np(n), nt(n), epsp(n), epst(n), epsf(n), vzp(n), vzt(n), vzf(n);
    copy_d2h(np.data(),   fluids_[0].n,   n);
    copy_d2h(nt.data(),   fluids_[1].n,   n);
    copy_d2h(epsp.data(), fluids_[0].eps, n);
    copy_d2h(epst.data(), fluids_[1].eps, n);
    copy_d2h(epsf.data(), fluids_[2].eps, n);
    copy_d2h(vzp.data(),  fluids_[0].vz,  n);
    copy_d2h(vzt.data(),  fluids_[1].vz,  n);
    copy_d2h(vzf.data(),  fluids_[2].vz,  n);

    std::ofstream ofs(filepath);
    if (!ofs) return;
    ofs << "x,z,n_proj,n_targ,eps_proj,eps_targ,eps_fb,vz_proj,vz_targ,vz_fb\n";
    const int j_mid = cfg_.grid.ny / 2;
    ofs << std::scientific << std::setprecision(6);
    for (int k = 0; k < cfg_.grid.nz; ++k) {
        for (int i = 0; i < cfg_.grid.nx; ++i) {
            const int id = cfg_.grid.idx(i, j_mid, k);
            ofs << cfg_.grid.x(i) << "," << cfg_.grid.z(k) << ","
                << np[id] << "," << nt[id] << ","
                << epsp[id] << "," << epst[id] << "," << epsf[id] << ","
                << vzp[id] << "," << vzt[id] << "," << vzf[id] << "\n";
        }
    }
}

void MultiFluidSolver::run(bool verbose) {
    mkdir(cfg_.out_dir.c_str(), 0755);

    if (verbose) {
        Real g_cm, v_cm;
        cm_kinematics_from_sqrts(cfg_.sqrts_nn, g_cm, v_cm);
        printf("==========================================================================\n");
        printf(" 3-Fluid Relativistic Hydrodynamics (CUDA 3FD)\n");
#ifdef __CUDACC__
        printf(" Backend : NVIDIA CUDA GPU\n");
#else
        printf(" Backend : Host CPU Fallback (compile with nvcc for CUDA GPU)\n");
#endif
        printf(" Preset  : %s | A1=%d + A2=%d | sqrt(s_NN)=%.3f GeV (gamma_cm=%.2f) | b=%.2f fm\n",
               cfg_.preset_name.c_str(), cfg_.A_proj, cfg_.A_targ, cfg_.sqrts_nn, g_cm, cfg_.impact_b);
        printf(" Grid    : %dx%dx%d (dx=%.3f, dy=%.3f, dz=%.4f fm) | CFL=%.2f | CFO=%s\n",
               cfg_.grid.nx, cfg_.grid.ny, cfg_.grid.nz,
               cfg_.grid.dx, cfg_.grid.dy, cfg_.grid.dz, cfg_.cfl,
               cfg_.freezeout.enabled ? "ON" : "OFF");
        printf("==========================================================================\n");
        printf("%6s %8s %9s %11s %8s %8s %9s %9s\n",
               "Step", "t[fm/c]", "B_all", "E_all[GeV]", "E_fb/E", "E_fo/E", "max(n/n0)", "max_eps");
    }

    auto print_diag = [&](const Diagnostics& d) {
        if (!verbose) return;
        const Real B_all = d.total_baryon + d.fo_baryon;
        const Real E_all = d.total_energy + d.fo_energy;
        printf("%6d %8.3f %9.2f %11.2f %7.2f%% %7.2f%% %9.3f %9.3f\n",
               step_, d.time, B_all, E_all,
               100.0 * d.fireball_fraction, 100.0 * d.fo_fraction,
               d.max_n_over_n0, d.max_eps);
        fflush(stdout);
    };

    print_diag(compute_diagnostics());

    while (step_ < cfg_.max_steps && time_ < cfg_.t_max) {
        step();
        if (cfg_.diag_interval > 0 && (step_ % cfg_.diag_interval == 0)) {
            print_diag(compute_diagnostics());
        }
        if (cfg_.output_interval > 0 && (step_ % cfg_.output_interval == 0)) {
            std::ostringstream oss;
            oss << cfg_.out_dir << "/xz_step_" << std::setw(4) << std::setfill('0') << step_ << ".csv";
            write_xz_slice_csv(oss.str());
        }
    }

    if (cfg_.diag_interval <= 0 || (step_ % cfg_.diag_interval != 0)) {
        print_diag(compute_diagnostics());
    }

    if (cfg_.freezeout.enabled) {
        write_freezeout_spectra_csv(cfg_.out_dir + "/freezeout_spectra.csv");
        if (verbose) {
            const FreezeoutAccum h = get_freezeout_accum();
            printf("--------------------------------------------------------------------------\n");
            printf(" CFO Summary: B_fo=%.2f, E_fo=%.2f GeV, <t_fo>=%.2f fm/c, <rT_fo>=%.2f fm\n",
                   h.B_fo, h.E_fo,
                   (h.E_fo > 0.0 ? h.t_weighted_E / h.E_fo : 0.0),
                   (h.E_fo > 0.0 ? h.rT_weighted_E / h.E_fo : 0.0));
            printf(" Spectra saved to %s/freezeout_spectra.csv\n", cfg_.out_dir.c_str());
        }
    }
}

} // namespace hydro3fd
