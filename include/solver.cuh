#pragma once

#include "types.cuh"
#include "init_nuclei.cuh"
#include <vector>
#include <string>

namespace hydro3fd {

// ============================================================================
// GPU/Host Multi-Fluid Hydrodynamic Solver
// ============================================================================
class MultiFluidSolver {
public:
    explicit MultiFluidSolver(const SimConfig& cfg);
    ~MultiFluidSolver();

    MultiFluidSolver(const MultiFluidSolver&) = delete;
    MultiFluidSolver& operator=(const MultiFluidSolver&) = delete;

    // Initialize boosted Woods-Saxon projectile & target nuclei
    void init_collision();

    // Initialize a 1D relativistic Riemann shock tube along z (for verification)
    void init_shock_tube_z(Real epsL, Real nL, Real epsR, Real nR);

    // Advance by one SSP-RK2 timestep (returns actual dt taken)
    Real step();

    // Run full simulation up to t_max or max_steps
    void run(bool verbose = true);

    // Compute global conserved quantities & maxima
    Diagnostics compute_diagnostics() const;

    // Export 2D reaction-plane (y=0, x-z slice) CSV for visualization
    void write_xz_slice_csv(const std::string& filepath) const;

    // Export continuous freeze-out spectra (dB/dy, dE/dy, v1(y), v2(y), u_T) to CSV
    void write_freezeout_spectra_csv(const std::string& filepath) const;

    // Retrieve cumulative continuous freeze-out observables & spectra
    FreezeoutAccum get_freezeout_accum() const;

    // Accessors
    Real current_time() const { return time_; }
    int  current_step() const { return step_; }
    const SimConfig& config() const { return cfg_; }

    // Download a fluid's primitive fields to host vectors (for tests/analysis)
    void download_fluid_prim(int fluid_id, std::vector<Real>& n_out,
                             std::vector<Real>& eps_out, std::vector<Real>& P_out,
                             std::vector<Real>& vz_out) const;

private:
    void allocate_buffers();
    void free_buffers();
    void alloc_soa(FluidSoA& soa, int num_cells);
    void free_soa(FluidSoA& soa);
    void alloc_cons_only(FluidSoA& soa, int num_cells);
    void free_cons_only(FluidSoA& soa);

    SimConfig cfg_;
    Real time_ = 0.0;
    int  step_ = 0;

    // Primary state U^n and primitives for all 3 fluids
    FluidSoA fluids_[NUM_FLUIDS];

    // RK2 intermediate state U* (with primitives)
    FluidSoA stage_[NUM_FLUIDS];

    // RHS buffers (flux divergence + friction source) for each fluid
    FluidSoA rhs_[NUM_FLUIDS];

    // Continuous freeze-out GPU/Host accumulator
    FreezeoutAccum* fo_accum_ = nullptr;
};

// ============================================================================
// Kernel Launch Wrappers (implemented in src/kernels.cu)
// ============================================================================
void launch_init_collision(const Grid3D& grid, const NucleusParams& proj,
                           const NucleusParams& targ, EosType eos_type,
                           FluidSoA fluids[NUM_FLUIDS]);

void launch_init_shock_tube_z(const Grid3D& grid, Real epsL, Real nL,
                              Real epsR, Real nR, EosType eos_type,
                              FluidSoA& fluid_p, FluidSoA& fluid_t, FluidSoA& fluid_f);

void launch_compute_rhs(const Grid3D& grid, EosType eos_type, LimiterType limiter,
                        const FrictionParams& friction, Real dt,
                        const FluidSoA state[NUM_FLUIDS],
                        FluidSoA rhs[NUM_FLUIDS]);

void launch_rk2_stage1(const Grid3D& grid, EosType eos_type, Real dt,
                       const FluidSoA u_n[NUM_FLUIDS],
                       const FluidSoA rhs[NUM_FLUIDS],
                       FluidSoA u_star[NUM_FLUIDS]);

void launch_rk2_stage2(const Grid3D& grid, EosType eos_type, Real dt,
                       FluidSoA u_n[NUM_FLUIDS],
                       const FluidSoA u_star[NUM_FLUIDS],
                       const FluidSoA rhs[NUM_FLUIDS]);

void launch_continuous_freezeout(const Grid3D& grid, EosType eos_type,
                                 const FreezeoutParams& fo_params,
                                 Real time, Real dt,
                                 FluidSoA fluids[NUM_FLUIDS],
                                 FreezeoutAccum* fo_accum);

Diagnostics launch_diagnostics(const Grid3D& grid, Real time,
                               const FluidSoA fluids[NUM_FLUIDS],
                               const FreezeoutAccum* fo_accum);

} // namespace hydro3fd
