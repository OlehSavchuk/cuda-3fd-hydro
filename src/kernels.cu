#include "solver.cuh"
#include "eos.cuh"
#include "c2p.cuh"
#include "friction.cuh"
#include "freezeout.cuh"
#include "riemann.cuh"
#include "init_nuclei.cuh"

#include <cmath>
#include <vector>

namespace hydro3fd {

// ============================================================================
// Device / Host Core Cell Functions
// ============================================================================

HD inline void init_collision_cell(int i, int j, int k, const Grid3D& grid,
                                   const NucleusParams& proj, const NucleusParams& targ,
                                   EosType eos_type,
                                   FluidSoA f_p, FluidSoA f_t, FluidSoA f_f) {
    const int id = grid.idx(i, j, k);
    const Real x = grid.x(i);
    const Real y = grid.y(j);
    const Real z = grid.z(k);

    auto init_nucleus = [&](const NucleusParams& nuc, FluidSoA& fl) {
        const Real n = eval_woods_saxon(x, y, z, nuc);
        if (n > N_VAC) {
            Real eps_cold, P_cold, dPdN;
            eos::nuclear_cold_matter(n, eps_cold, P_cold, dPdN);
            // Use cold nuclear matter energy density (or m_N * n for Ideal QGP)
            const Real eps = (eos_type == EOS_IDEAL_QGP) ? (M_NUCLEON * n) : fmax(eps_cold, M_NUCLEON * n * 0.95);
            PrimState p;
            p.n     = n;
            p.eps   = eps;
            p.P     = eos::pressure(eps, n, eos_type);
            p.vx    = 0.0;
            p.vy    = 0.0;
            p.vz    = nuc.vz;
            p.gamma = nuc.gamma;
            fl.store_prim(id, p);
            fl.store_cons(id, c2p::prim_to_cons(p));
        } else {
            fl.store_prim(id, PrimState::vacuum());
            fl.store_cons(id, ConsState::zero());
        }
    };

    init_nucleus(proj, f_p);
    init_nucleus(targ, f_t);

    // Fireball starts as vacuum
    f_f.store_prim(id, PrimState::vacuum());
    f_f.store_cons(id, ConsState::zero());
}

HD inline void init_shock_tube_cell(int i, int j, int k, const Grid3D& grid,
                                    Real epsL, Real nL, Real epsR, Real nR,
                                    EosType eos_type,
                                    FluidSoA f_p, FluidSoA f_t, FluidSoA f_f) {
    const int id = grid.idx(i, j, k);
    const Real z = grid.z(k);
    const bool is_left = (z < 0.0);

    PrimState p = PrimState::vacuum();
    p.n   = is_left ? nL : nR;
    p.eps = is_left ? epsL : epsR;
    p.P   = eos::pressure(p.eps, p.n, eos_type);
    f_p.store_prim(id, p);
    f_p.store_cons(id, c2p::prim_to_cons(p));

    f_t.store_prim(id, PrimState::vacuum());
    f_t.store_cons(id, ConsState::zero());
    f_f.store_prim(id, PrimState::vacuum());
    f_f.store_cons(id, ConsState::zero());
}

// Compute flux divergence (-dF^x/dx - dF^y/dy - dF^z/dz) for one fluid at cell (i,j,k)
HD inline ConsState cell_flux_divergence(int i, int j, int k, const Grid3D& grid,
                                         EosType eos_type, LimiterType limiter,
                                         const FluidSoA& fl) {
    ConsState div = ConsState::zero();

    // Helper for one axis
    auto add_axis_div = [&](int coord, int n_axis, Real d_axis, int di, int dj, int dk, int dir) {
        if (n_axis <= 4) return; // Inactive / 1D-2D collapsed axis
        if (coord < 2 || coord >= n_axis - 2) return; // Ghost zone

        const PrimState pm2 = fl.load_prim(grid.idx(i - 2 * di, j - 2 * dj, k - 2 * dk));
        const PrimState pm1 = fl.load_prim(grid.idx(i - di,     j - dj,     k - dk));
        const PrimState p0  = fl.load_prim(grid.idx(i,          j,          k));
        const PrimState pp1 = fl.load_prim(grid.idx(i + di,     j + dj,     k + dk));
        const PrimState pp2 = fl.load_prim(grid.idx(i + 2 * di, j + 2 * dj, k + 2 * dk));

        // Left interface (i - 1/2)
        PrimState pL_m, pR_m;
        riemann::reconstruct_interface(pm2, pm1, p0, pp1, limiter, eos_type, pL_m, pR_m);
        const ConsState Fm = riemann::hlle_flux(pL_m, pR_m, eos_type, dir);

        // Right interface (i + 1/2)
        PrimState pL_p, pR_p;
        riemann::reconstruct_interface(pm1, p0, pp1, pp2, limiter, eos_type, pL_p, pR_p);
        const ConsState Fp = riemann::hlle_flux(pL_p, pR_p, eos_type, dir);

        const Real inv_d = 1.0 / d_axis;
        div.N  -= (Fp.N  - Fm.N)  * inv_d;
        div.E  -= (Fp.E  - Fm.E)  * inv_d;
        div.Mx -= (Fp.Mx - Fm.Mx) * inv_d;
        div.My -= (Fp.My - Fm.My) * inv_d;
        div.Mz -= (Fp.Mz - Fm.Mz) * inv_d;
    };

    add_axis_div(i, grid.nx, grid.dx, 1, 0, 0, 0);
    add_axis_div(j, grid.ny, grid.dy, 0, 1, 0, 1);
    add_axis_div(k, grid.nz, grid.dz, 0, 0, 1, 2);

    return div;
}

HD inline void compute_rhs_cell(int i, int j, int k, const Grid3D& grid,
                                EosType eos_type, LimiterType limiter,
                                const FrictionParams& fp, Real dt,
                                FluidSoA s_p, FluidSoA s_t, FluidSoA s_f,
                                FluidSoA r_p, FluidSoA r_t, FluidSoA r_f) {
    const int id = grid.idx(i, j, k);

    // 1. Flux divergences for all 3 fluids
    ConsState rhs_p = cell_flux_divergence(i, j, k, grid, eos_type, limiter, s_p);
    ConsState rhs_t = cell_flux_divergence(i, j, k, grid, eos_type, limiter, s_t);
    ConsState rhs_f = cell_flux_divergence(i, j, k, grid, eos_type, limiter, s_f);

    // 2. Inter-fluid friction sources (only in interior cells)
    const bool in_x = (grid.nx <= 4) || (i >= 2 && i < grid.nx - 2);
    const bool in_y = (grid.ny <= 4) || (j >= 2 && j < grid.ny - 2);
    const bool in_z = (grid.nz <= 4) || (k >= 2 && k < grid.nz - 2);

    if (fp.enabled && in_x && in_y && in_z) {
        const PrimState pp = s_p.load_prim(id);
        const PrimState pt = s_t.load_prim(id);
        const PrimState pf = s_f.load_prim(id);

        const ConsState cp = s_p.load_cons(id);
        const ConsState ct = s_t.load_cons(id);
        const ConsState cf = s_f.load_cons(id);

        ConsState Sp, St, Sf;
        friction::compute_sources(pp, pt, pf, cp, ct, cf, fp, eos_type, dt, Sp, St, Sf);

        rhs_p.E += Sp.E; rhs_p.Mx += Sp.Mx; rhs_p.My += Sp.My; rhs_p.Mz += Sp.Mz;
        rhs_t.E += St.E; rhs_t.Mx += St.Mx; rhs_t.My += St.My; rhs_t.Mz += St.Mz;
        rhs_f.E += Sf.E; rhs_f.Mx += Sf.Mx; rhs_f.My += Sf.My; rhs_f.Mz += Sf.Mz;
    }

    r_p.store_cons(id, rhs_p);
    r_t.store_cons(id, rhs_t);
    r_f.store_cons(id, rhs_f);
}

HD inline void rk2_stage1_cell(int id, EosType eos_type, Real dt,
                               FluidSoA u_n, FluidSoA rhs, FluidSoA u_star) {
    const ConsState cn = u_n.load_cons(id);
    const ConsState r  = rhs.load_cons(id);
    ConsState cs;
    cs.N  = fmax(cn.N + dt * r.N, Real(0.0));
    cs.E  = fmax(cn.E + dt * r.E, Real(0.0));
    cs.Mx = cn.Mx + dt * r.Mx;
    cs.My = cn.My + dt * r.My;
    cs.Mz = cn.Mz + dt * r.Mz;

    PrimState p;
    c2p::cons_to_prim(cs, eos_type, p, u_n.P[id]);
    // Re-sync conservative state if vacuum floor or causality clamp acted
    if (cs.E <= EPS_VAC) cs = ConsState::zero();
    u_star.store_cons(id, cs);
    u_star.store_prim(id, p);
}

HD inline void rk2_stage2_cell(int id, EosType eos_type, Real dt,
                               FluidSoA u_n, FluidSoA u_star, FluidSoA rhs) {
    const ConsState cn = u_n.load_cons(id);
    const ConsState cs = u_star.load_cons(id);
    const ConsState r  = rhs.load_cons(id);

    // SSP-RK2 (Heun): U^{n+1} = 0.5 * U^n + 0.5 * (U* + dt * RHS(U*))
    ConsState cnew;
    cnew.N  = fmax(Real(0.5) * (cn.N  + cs.N  + dt * r.N),  Real(0.0));
    cnew.E  = fmax(Real(0.5) * (cn.E  + cs.E  + dt * r.E),  Real(0.0));
    cnew.Mx = Real(0.5) * (cn.Mx + cs.Mx + dt * r.Mx);
    cnew.My = Real(0.5) * (cn.My + cs.My + dt * r.My);
    cnew.Mz = Real(0.5) * (cn.Mz + cs.Mz + dt * r.Mz);

    PrimState p;
    c2p::cons_to_prim(cnew, eos_type, p, u_star.P[id]);
    if (cnew.E <= EPS_VAC) cnew = ConsState::zero();
    u_n.store_cons(id, cnew);
    u_n.store_prim(id, p);
}

// Outflow (diode / zero-gradient) boundary conditions on ghost layers
// Allows outgoing flow freely; prevents phantom inflow from outside the box.
HD inline void apply_outflow_bc_cell(int i, int j, int k, const Grid3D& grid, FluidSoA fl) {
    int ic = i, jc = j, kc = k;
    bool inward = false;

    if (grid.nx > 4) {
        if (i < 2) { ic = 2; }
        else if (i >= grid.nx - 2) { ic = grid.nx - 3; }
    }
    if (grid.ny > 4) {
        if (j < 2) { jc = 2; }
        else if (j >= grid.ny - 2) { jc = grid.ny - 3; }
    }
    if (grid.nz > 4) {
        if (k < 2) { kc = 2; }
        else if (k >= grid.nz - 2) { kc = grid.nz - 3; }
    }

    if (ic == i && jc == j && kc == k) return;
    const int dst = grid.idx(i, j, k);
    const int src = grid.idx(ic, jc, kc);
    const PrimState p_src = fl.load_prim(src);

    if (grid.nx > 4 && ((i < 2 && p_src.vx > 1.0e-6) || (i >= grid.nx - 2 && p_src.vx < -1.0e-6))) inward = true;
    if (grid.ny > 4 && ((j < 2 && p_src.vy > 1.0e-6) || (j >= grid.ny - 2 && p_src.vy < -1.0e-6))) inward = true;
    if (grid.nz > 4 && ((k < 2 && p_src.vz > 1.0e-6) || (k >= grid.nz - 2 && p_src.vz < -1.0e-6))) inward = true;

    if (inward) {
        fl.store_cons(dst, ConsState::zero());
        fl.store_prim(dst, PrimState::vacuum());
    } else {
        fl.store_cons(dst, fl.load_cons(src));
        fl.store_prim(dst, p_src);
    }
}

HD inline void add_accum(Real* addr, Real val) {
#ifdef __CUDA_ARCH__
    atomicAdd(addr, val);
#else
    *addr += val;
#endif
}

// Continuous Freeze-Out cell update: exact exponential decoupling + spectrum accumulation
HD inline void continuous_freezeout_cell(int i, int j, int k, const Grid3D& grid,
                                         EosType eos_type, const FreezeoutParams& fp,
                                         Real time, Real dt,
                                         FluidSoA f_p, FluidSoA f_t, FluidSoA f_f,
                                         FreezeoutAccum* accum) {
    const bool in_x = (grid.nx <= 4) || (i >= 2 && i < grid.nx - 2);
    const bool in_y = (grid.ny <= 4) || (j >= 2 && j < grid.ny - 2);
    const bool in_z = (grid.nz <= 4) || (k >= 2 && k < grid.nz - 2);
    if (!in_x || !in_y || !in_z) return;

    const int id = grid.idx(i, j, k);
    const Real eps_tot = f_p.eps[id] + f_t.eps[id] + f_f.eps[id];
    if (eps_tot <= EPS_VAC) return;

    const Real dV = grid.cell_volume();
    const Real x  = grid.x(i);
    const Real y  = grid.y(j);
    const Real rT = sqrt(x * x + y * y);

    FluidSoA fls[3] = {f_p, f_t, f_f};
    for (int f = 0; f < NUM_FLUIDS; ++f) {
        const PrimState prim = fls[f].load_prim(id);
        if (prim.eps <= EPS_VAC) continue;

        Real frac = freezeout::decouple_fraction(eps_tot, prim, eos_type, fp, dt);
        if (frac <= Real(1.0e-12)) continue;

        const ConsState c = fls[f].load_cons(id);
        // If remainder would fall below vacuum floor, emit the entire cell cleanly
        if ((1.0 - frac) * c.E <= EPS_VAC) {
            frac = 1.0;
        }

        const Real dB  = frac * c.N  * dV;
        const Real dE  = frac * c.E  * dV;
        const Real dPx = frac * c.Mx * dV;
        const Real dPy = frac * c.My * dV;
        const Real dPz = frac * c.Mz * dV;

        // Update remaining hydro fluid state
        if (frac >= 1.0) {
            fls[f].store_cons(id, ConsState::zero());
            fls[f].store_prim(id, PrimState::vacuum());
        } else {
            const Real rem = 1.0 - frac;
            ConsState c_rem{c.N * rem, c.E * rem, c.Mx * rem, c.My * rem, c.Mz * rem};
            PrimState p_rem;
            c2p::cons_to_prim(c_rem, eos_type, p_rem, prim.P);
            fls[f].store_cons(id, c_rem);
            fls[f].store_prim(id, p_rem);
        }

        // Accumulate exact decoupled conserved quantities
        add_accum(&accum->B_fo,  dB);
        add_accum(&accum->E_fo,  dE);
        add_accum(&accum->Px_fo, dPx);
        add_accum(&accum->Py_fo, dPy);
        add_accum(&accum->Pz_fo, dPz);
        add_accum(&accum->t_weighted_E,  time * dE);
        add_accum(&accum->rT_weighted_E, rT   * dE);

        // Bin rapidity distribution & anisotropic flow (v1, v2)
        const Real vz_clamped = clamp_val(prim.vz, Real(-0.9999999), Real(0.9999999));
        const Real rap = Real(0.5) * log((1.0 + vz_clamped) / (1.0 - vz_clamped));
        const Real y_norm = (rap + fp.y_max) / (2.0 * fp.y_max);
        const int y_bin = static_cast<int>(floor(y_norm * CFO_NY_BINS));
        if (y_bin >= 0 && y_bin < CFO_NY_BINS) {
            const Real dy = (2.0 * fp.y_max) / CFO_NY_BINS;
            add_accum(&accum->dB_dy[y_bin], dB / dy);
            add_accum(&accum->dE_dy[y_bin], dE / dy);

            const Real vT2 = prim.vx * prim.vx + prim.vy * prim.vy;
            if (vT2 > Real(1.0e-12)) {
                const Real vT = sqrt(vT2);
                const Real cos_phi  = prim.vx / vT;
                const Real cos_2phi = (prim.vx * prim.vx - prim.vy * prim.vy) / vT2;
                add_accum(&accum->v1_num_y[y_bin],   dE * cos_phi);
                add_accum(&accum->v2_num_y[y_bin],   dE * cos_2phi);
                add_accum(&accum->flow_den_y[y_bin], dE);
            }
        }

        // Bin transverse 4-velocity u_T = gamma * v_T
        const Real uT = prim.gamma * sqrt(prim.vx * prim.vx + prim.vy * prim.vy);
        const int u_bin = static_cast<int>(floor((uT / fp.uT_max) * CFO_NUT_BINS));
        if (u_bin >= 0 && u_bin < CFO_NUT_BINS) {
            const Real duT = fp.uT_max / CFO_NUT_BINS;
            add_accum(&accum->dB_duT[u_bin], dB / duT);
            add_accum(&accum->dE_duT[u_bin], dE / duT);
        }
    }
}

// ============================================================================
// CUDA __global__ Kernels & Launchers
// ============================================================================

#ifdef __CUDACC__

GLOBAL void init_collision_kernel(Grid3D grid, NucleusParams proj, NucleusParams targ,
                                  EosType eos_type, FluidSoA f_p, FluidSoA f_t, FluidSoA f_f) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i < grid.nx && j < grid.ny && k < grid.nz) {
        init_collision_cell(i, j, k, grid, proj, targ, eos_type, f_p, f_t, f_f);
    }
}

GLOBAL void init_shock_tube_kernel(Grid3D grid, Real epsL, Real nL, Real epsR, Real nR,
                                   EosType eos_type, FluidSoA f_p, FluidSoA f_t, FluidSoA f_f) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i < grid.nx && j < grid.ny && k < grid.nz) {
        init_shock_tube_cell(i, j, k, grid, epsL, nL, epsR, nR, eos_type, f_p, f_t, f_f);
    }
}

GLOBAL void compute_rhs_kernel(Grid3D grid, EosType eos_type, LimiterType limiter,
                               FrictionParams fp, Real dt,
                               FluidSoA s_p, FluidSoA s_t, FluidSoA s_f,
                               FluidSoA r_p, FluidSoA r_t, FluidSoA r_f) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i < grid.nx && j < grid.ny && k < grid.nz) {
        compute_rhs_cell(i, j, k, grid, eos_type, limiter, fp, dt,
                         s_p, s_t, s_f, r_p, r_t, r_f);
    }
}

GLOBAL void rk2_stage1_kernel(int n_cells, EosType eos_type, Real dt,
                              FluidSoA u_n, FluidSoA rhs, FluidSoA u_star) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id < n_cells) {
        rk2_stage1_cell(id, eos_type, dt, u_n, rhs, u_star);
    }
}

GLOBAL void rk2_stage2_kernel(int n_cells, EosType eos_type, Real dt,
                              FluidSoA u_n, FluidSoA u_star, FluidSoA rhs) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id < n_cells) {
        rk2_stage2_cell(id, eos_type, dt, u_n, u_star, rhs);
    }
}

GLOBAL void apply_bc_kernel(Grid3D grid, FluidSoA fl) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i < grid.nx && j < grid.ny && k < grid.nz) {
        apply_outflow_bc_cell(i, j, k, grid, fl);
    }
}

GLOBAL void continuous_freezeout_kernel(Grid3D grid, EosType eos_type, FreezeoutParams fp,
                                        Real time, Real dt,
                                        FluidSoA f_p, FluidSoA f_t, FluidSoA f_f,
                                        FreezeoutAccum* accum) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i < grid.nx && j < grid.ny && k < grid.nz) {
        continuous_freezeout_cell(i, j, k, grid, eos_type, fp, time, dt, f_p, f_t, f_f, accum);
    }
}

struct DiagPartial {
    Real sums[9]; // Bp, Bt, Ep, Et, Ef, Px, Py, Pz, B_tot
    Real maxs[3]; // max_n, max_eps, max_gamma
};

GLOBAL void diagnostics_reduce_kernel(Grid3D grid, FluidSoA f_p, FluidSoA f_t, FluidSoA f_f,
                                      DiagPartial* out_blocks) {
    __shared__ Real s_sums[256][9];
    __shared__ Real s_maxs[256][3];

    const int n_cells = grid.num_cells();
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + tid;

    Real l_sums[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    Real l_maxs[3] = {0, 0, 1.0};

    if (gid < n_cells) {
        const int i = gid % grid.nx;
        const int j = (gid / grid.nx) % grid.ny;
        const int k = gid / (grid.nx * grid.ny);
        const bool in_x = (grid.nx <= 4) || (i >= 2 && i < grid.nx - 2);
        const bool in_y = (grid.ny <= 4) || (j >= 2 && j < grid.ny - 2);
        const bool in_z = (grid.nz <= 4) || (k >= 2 && k < grid.nz - 2);

        if (in_x && in_y && in_z) {
            const Real Np = f_p.N[gid], Nt = f_t.N[gid], Nf = f_f.N[gid];
            const Real Ep = f_p.E[gid], Et = f_t.E[gid], Ef = f_f.E[gid];
            l_sums[0] = Np;
            l_sums[1] = Nt;
            l_sums[2] = Ep;
            l_sums[3] = Et;
            l_sums[4] = Ef;
            l_sums[5] = f_p.Mx[gid] + f_t.Mx[gid] + f_f.Mx[gid];
            l_sums[6] = f_p.My[gid] + f_t.My[gid] + f_f.My[gid];
            l_sums[7] = f_p.Mz[gid] + f_t.Mz[gid] + f_f.Mz[gid];
            l_sums[8] = Np + Nt + Nf;

            l_maxs[0] = f_p.n[gid] + f_t.n[gid] + f_f.n[gid];
            l_maxs[1] = f_p.eps[gid] + f_t.eps[gid] + f_f.eps[gid];
            l_maxs[2] = fmax(f_p.gamma[gid], fmax(f_t.gamma[gid], f_f.gamma[gid]));
        }
    }

    for (int m = 0; m < 9; ++m) s_sums[tid][m] = l_sums[m];
    for (int m = 0; m < 3; ++m) s_maxs[tid][m] = l_maxs[m];
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            for (int m = 0; m < 9; ++m) s_sums[tid][m] += s_sums[tid + stride][m];
            for (int m = 0; m < 3; ++m) s_maxs[tid][m] = fmax(s_maxs[tid][m], s_maxs[tid + stride][m]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        for (int m = 0; m < 9; ++m) out_blocks[blockIdx.x].sums[m] = s_sums[0][m];
        for (int m = 0; m < 3; ++m) out_blocks[blockIdx.x].maxs[m] = s_maxs[0][m];
    }
}

static inline dim3 make_3d_grid(const Grid3D& g, dim3 block) {
    return dim3((g.nx + block.x - 1) / block.x,
                (g.ny + block.y - 1) / block.y,
                (g.nz + block.z - 1) / block.z);
}

#endif // __CUDACC__

// ============================================================================
// Public Kernel Launchers (GPU or CPU Fallback)
// ============================================================================

void launch_init_collision(const Grid3D& grid, const NucleusParams& proj,
                           const NucleusParams& targ, EosType eos_type,
                           FluidSoA fluids[NUM_FLUIDS]) {
#ifdef __CUDACC__
    dim3 block(8, 8, 4);
    dim3 gr = make_3d_grid(grid, block);
    init_collision_kernel<<<gr, block>>>(grid, proj, targ, eos_type,
                                         fluids[0], fluids[1], fluids[2]);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
#else
    for (int k = 0; k < grid.nz; ++k)
        for (int j = 0; j < grid.ny; ++j)
            for (int i = 0; i < grid.nx; ++i)
                init_collision_cell(i, j, k, grid, proj, targ, eos_type,
                                    fluids[0], fluids[1], fluids[2]);
#endif
}

void launch_init_shock_tube_z(const Grid3D& grid, Real epsL, Real nL,
                              Real epsR, Real nR, EosType eos_type,
                              FluidSoA& fluid_p, FluidSoA& fluid_t, FluidSoA& fluid_f) {
#ifdef __CUDACC__
    dim3 block(8, 8, 4);
    dim3 gr = make_3d_grid(grid, block);
    init_shock_tube_kernel<<<gr, block>>>(grid, epsL, nL, epsR, nR, eos_type,
                                          fluid_p, fluid_t, fluid_f);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
#else
    for (int k = 0; k < grid.nz; ++k)
        for (int j = 0; j < grid.ny; ++j)
            for (int i = 0; i < grid.nx; ++i)
                init_shock_tube_cell(i, j, k, grid, epsL, nL, epsR, nR, eos_type,
                                     fluid_p, fluid_t, fluid_f);
#endif
}

void launch_compute_rhs(const Grid3D& grid, EosType eos_type, LimiterType limiter,
                        const FrictionParams& friction, Real dt,
                        const FluidSoA state[NUM_FLUIDS],
                        FluidSoA rhs[NUM_FLUIDS]) {
#ifdef __CUDACC__
    dim3 block(8, 8, 4);
    dim3 gr = make_3d_grid(grid, block);
    compute_rhs_kernel<<<gr, block>>>(grid, eos_type, limiter, friction, dt,
                                      state[0], state[1], state[2],
                                      rhs[0], rhs[1], rhs[2]);
    CUDA_CHECK(cudaGetLastError());
#else
    for (int k = 0; k < grid.nz; ++k)
        for (int j = 0; j < grid.ny; ++j)
            for (int i = 0; i < grid.nx; ++i)
                compute_rhs_cell(i, j, k, grid, eos_type, limiter, friction, dt,
                                 state[0], state[1], state[2],
                                 rhs[0], rhs[1], rhs[2]);
#endif
}

void launch_rk2_stage1(const Grid3D& grid, EosType eos_type, Real dt,
                       const FluidSoA u_n[NUM_FLUIDS],
                       const FluidSoA rhs[NUM_FLUIDS],
                       FluidSoA u_star[NUM_FLUIDS]) {
    const int n_cells = grid.num_cells();
#ifdef __CUDACC__
    const int threads = 256;
    const int blocks = (n_cells + threads - 1) / threads;
    dim3 b3(8, 8, 4);
    dim3 g3 = make_3d_grid(grid, b3);
    for (int f = 0; f < NUM_FLUIDS; ++f) {
        rk2_stage1_kernel<<<blocks, threads>>>(n_cells, eos_type, dt,
                                               u_n[f], rhs[f], u_star[f]);
        apply_bc_kernel<<<g3, b3>>>(grid, u_star[f]);
    }
    CUDA_CHECK(cudaGetLastError());
#else
    for (int f = 0; f < NUM_FLUIDS; ++f) {
        for (int id = 0; id < n_cells; ++id) {
            rk2_stage1_cell(id, eos_type, dt, u_n[f], rhs[f], u_star[f]);
        }
        for (int k = 0; k < grid.nz; ++k)
            for (int j = 0; j < grid.ny; ++j)
                for (int i = 0; i < grid.nx; ++i)
                    apply_outflow_bc_cell(i, j, k, grid, u_star[f]);
    }
#endif
}

void launch_rk2_stage2(const Grid3D& grid, EosType eos_type, Real dt,
                       FluidSoA u_n[NUM_FLUIDS],
                       const FluidSoA u_star[NUM_FLUIDS],
                       const FluidSoA rhs[NUM_FLUIDS]) {
    const int n_cells = grid.num_cells();
#ifdef __CUDACC__
    const int threads = 256;
    const int blocks = (n_cells + threads - 1) / threads;
    dim3 b3(8, 8, 4);
    dim3 g3 = make_3d_grid(grid, b3);
    for (int f = 0; f < NUM_FLUIDS; ++f) {
        rk2_stage2_kernel<<<blocks, threads>>>(n_cells, eos_type, dt,
                                               u_n[f], u_star[f], rhs[f]);
        apply_bc_kernel<<<g3, b3>>>(grid, u_n[f]);
    }
    CUDA_CHECK(cudaGetLastError());
#else
    for (int f = 0; f < NUM_FLUIDS; ++f) {
        for (int id = 0; id < n_cells; ++id) {
            rk2_stage2_cell(id, eos_type, dt, u_n[f], u_star[f], rhs[f]);
        }
        for (int k = 0; k < grid.nz; ++k)
            for (int j = 0; j < grid.ny; ++j)
                for (int i = 0; i < grid.nx; ++i)
                    apply_outflow_bc_cell(i, j, k, grid, u_n[f]);
    }
#endif
}

void launch_continuous_freezeout(const Grid3D& grid, EosType eos_type,
                                 const FreezeoutParams& fo_params,
                                 Real time, Real dt,
                                 FluidSoA fluids[NUM_FLUIDS],
                                 FreezeoutAccum* fo_accum) {
    if (!fo_params.enabled || !fo_accum) return;
#ifdef __CUDACC__
    dim3 b3(8, 8, 4);
    dim3 g3 = make_3d_grid(grid, b3);
    continuous_freezeout_kernel<<<g3, b3>>>(grid, eos_type, fo_params, time, dt,
                                            fluids[0], fluids[1], fluids[2], fo_accum);
    for (int f = 0; f < NUM_FLUIDS; ++f) {
        apply_bc_kernel<<<g3, b3>>>(grid, fluids[f]);
    }
    CUDA_CHECK(cudaGetLastError());
#else
    for (int k = 0; k < grid.nz; ++k)
        for (int j = 0; j < grid.ny; ++j)
            for (int i = 0; i < grid.nx; ++i)
                continuous_freezeout_cell(i, j, k, grid, eos_type, fo_params, time, dt,
                                          fluids[0], fluids[1], fluids[2], fo_accum);
    for (int f = 0; f < NUM_FLUIDS; ++f) {
        for (int k = 0; k < grid.nz; ++k)
            for (int j = 0; j < grid.ny; ++j)
                for (int i = 0; i < grid.nx; ++i)
                    apply_outflow_bc_cell(i, j, k, grid, fluids[f]);
    }
#endif
}

Diagnostics launch_diagnostics(const Grid3D& grid, Real time,
                               const FluidSoA fluids[NUM_FLUIDS],
                               const FreezeoutAccum* fo_accum) {
    const int n_cells = grid.num_cells();
    const Real dV = grid.cell_volume();
    Diagnostics d{};
    d.time = time;
    d.max_gamma = 1.0;

#ifdef __CUDACC__
    const int threads = 256;
    const int blocks = (n_cells + threads - 1) / threads;
    DiagPartial* d_partials = nullptr;
    CUDA_CHECK(cudaMalloc(&d_partials, blocks * sizeof(DiagPartial)));
    diagnostics_reduce_kernel<<<blocks, threads>>>(grid, fluids[0], fluids[1], fluids[2], d_partials);
    CUDA_CHECK(cudaGetLastError());

    std::vector<DiagPartial> h_partials(blocks);
    CUDA_CHECK(cudaMemcpy(h_partials.data(), d_partials, blocks * sizeof(DiagPartial), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_partials));

    Real sums[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    Real maxs[3] = {0, 0, 1.0};
    for (int b = 0; b < blocks; ++b) {
        for (int m = 0; m < 9; ++m) sums[m] += h_partials[b].sums[m];
        for (int m = 0; m < 3; ++m) maxs[m] = fmax(maxs[m], h_partials[b].maxs[m]);
    }
    d.baryon_proj     = sums[0] * dV;
    d.baryon_targ     = sums[1] * dV;
    d.energy_proj     = sums[2] * dV;
    d.energy_targ     = sums[3] * dV;
    d.energy_fireball = sums[4] * dV;
    d.total_Px        = sums[5] * dV;
    d.total_Py        = sums[6] * dV;
    d.total_Pz        = sums[7] * dV;
    d.total_baryon    = sums[8] * dV;
    d.total_energy    = d.energy_proj + d.energy_targ + d.energy_fireball;
    d.max_n_over_n0   = maxs[0] / N0_SAT;
    d.max_eps         = maxs[1];
    d.max_gamma       = maxs[2];
#else
    Real max_n = 0.0, max_eps = 0.0, max_g = 1.0;
    const int i0 = (grid.nx > 4) ? 2 : 0, i1 = (grid.nx > 4) ? grid.nx - 2 : grid.nx;
    const int j0 = (grid.ny > 4) ? 2 : 0, j1 = (grid.ny > 4) ? grid.ny - 2 : grid.ny;
    const int k0 = (grid.nz > 4) ? 2 : 0, k1 = (grid.nz > 4) ? grid.nz - 2 : grid.nz;
    for (int k = k0; k < k1; ++k) {
        for (int j = j0; j < j1; ++j) {
            for (int i = i0; i < i1; ++i) {
                const int id = grid.idx(i, j, k);
                const Real Np = fluids[0].N[id], Nt = fluids[1].N[id], Nf = fluids[2].N[id];
                const Real Ep = fluids[0].E[id], Et = fluids[1].E[id], Ef = fluids[2].E[id];
                d.baryon_proj     += Np;
                d.baryon_targ     += Nt;
                d.total_baryon    += Np + Nt + Nf;
                d.energy_proj     += Ep;
                d.energy_targ     += Et;
                d.energy_fireball += Ef;
                d.total_Px        += fluids[0].Mx[id] + fluids[1].Mx[id] + fluids[2].Mx[id];
                d.total_Py        += fluids[0].My[id] + fluids[1].My[id] + fluids[2].My[id];
                d.total_Pz        += fluids[0].Mz[id] + fluids[1].Mz[id] + fluids[2].Mz[id];

                max_n   = fmax(max_n, fluids[0].n[id] + fluids[1].n[id] + fluids[2].n[id]);
                max_eps = fmax(max_eps, fluids[0].eps[id] + fluids[1].eps[id] + fluids[2].eps[id]);
                max_g   = fmax(max_g, fmax(fluids[0].gamma[id], fmax(fluids[1].gamma[id], fluids[2].gamma[id])));
            }
        }
    }
    d.baryon_proj     *= dV;
    d.baryon_targ     *= dV;
    d.total_baryon    *= dV;
    d.energy_proj     *= dV;
    d.energy_targ     *= dV;
    d.energy_fireball *= dV;
    d.total_energy     = d.energy_proj + d.energy_targ + d.energy_fireball;
    d.total_Px        *= dV;
    d.total_Py        *= dV;
    d.total_Pz        *= dV;
    d.max_n_over_n0    = max_n / N0_SAT;
    d.max_eps          = max_eps;
    d.max_gamma        = max_g;
#endif

    d.fireball_fraction = (d.total_energy > 0.0) ? (d.energy_fireball / d.total_energy) : 0.0;

    if (fo_accum) {
        FreezeoutAccum h_fo{};
#ifdef __CUDACC__
        CUDA_CHECK(cudaMemcpy(&h_fo, fo_accum, sizeof(FreezeoutAccum), cudaMemcpyDeviceToHost));
#else
        h_fo = *fo_accum;
#endif
        d.fo_baryon   = h_fo.B_fo;
        d.fo_energy   = h_fo.E_fo;
        d.fo_Px       = h_fo.Px_fo;
        d.fo_Py       = h_fo.Py_fo;
        d.fo_Pz       = h_fo.Pz_fo;
        const Real E_all = d.total_energy + d.fo_energy;
        d.fo_fraction = (E_all > 0.0) ? (d.fo_energy / E_all) : 0.0;
    }
    return d;
}

} // namespace hydro3fd
