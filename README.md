# CUDA 3-Fluid Relativistic Hydrodynamics (`cuda-3fd-hydro`)

> **Note:** This codebase was built by **Antigravity**. While it includes an automated verification suite for basic conservation and numerical checks, thorough independent physics validation, GPU benchmarking, and further testing are needed before using it for research production. **Community input, bug reports, pull requests, and refinements are very welcome!**

A modular **3+1D Relativistic Three-Fluid Hydrodynamics (3FD)** solver written in **CUDA C++17**, designed to simulate heavy-ion collisions across five orders of magnitude in collision energy — from **FRIB** and **HADES** through **GSI/FAIR** and **RHIC** up to the **LHC**.

The codebase compiles natively for **NVIDIA GPUs** (`nvcc`) and includes a zero-dependency **CPU fallback** (`clang++`/`g++`) so the exact same physics kernels can be tested on CPU-only machines (such as macOS).

---

## Physics Model

### 1. Three-Fluid Equations (3FD)
The colliding system is decomposed into three coupled relativistic fluids $\alpha \in \{p, t, f\}$:
- **Projectile ($p$)** and **Target ($t$)**: Baryon-rich fluids initialized with Lorentz-contracted Woods-Saxon nuclear density profiles moving at $\pm v_{\text{cm}}$.
- **Fireball ($f$)**: Net-baryon-free created thermal matter populated dynamically by inelastic $p\text{--}t$ friction and coupled to $p, t$ via drag.

Each fluid satisfies:
$$\partial_\mu (n_\alpha u_\alpha^\mu) = 0$$
$$\partial_\mu T_p^{\mu\nu} = -F_p^\nu + F_{fp}^\nu, \qquad \partial_\mu T_t^{\mu\nu} = -F_t^\nu + F_{ft}^\nu, \qquad \partial_\mu T_f^{\mu\nu} = F_p^\nu + F_t^\nu - F_{fp}^\nu - F_{ft}^\nu$$
with $T_\alpha^{\mu\nu} = (\varepsilon_\alpha + P_\alpha) u_\alpha^\mu u_\alpha^\nu - P_\alpha g^{\mu\nu}$. Summing over all three fluids yields $\sum_\alpha \partial_\mu T_\alpha^{\mu\nu} = 0$ (exact total 4-momentum conservation, preserved to machine precision even under pairwise stiff-friction limiting).

### 2. Inter-Fluid Friction Across Energy Regimes (`include/friction.cuh`)
- **Low energies (FRIB, HADES)**: Strong elastic/quasi-elastic $NN$ stopping ($\sigma_P \sim 30\text{ mb}$), negligible fireball radiation below pion production threshold.
- **Intermediate energies (GSI/FAIR, RHIC BES)**: Both strong baryon stopping and growing inelastic fireball creation ($\sigma_E$).
- **High energies (RHIC, LHC)**: Partial nuclear transparency ($\sigma_P$ decreases with $\sqrt{s_{pt}}$), strong mid-rapidity fireball formation, and QGP-phase friction scaling.

### 3. Unified Equation of State (`include/eos.cuh`)
Three selectable, strictly causal ($0 \le c_s^2 < 1$) equations of state:
- `hadronic` (`EOS_HADRONIC_MF`): Skyrme-like nuclear mean-field ($n_0 = 0.16\text{ fm}^{-3}$, $E_{\text{bind}} = -16\text{ MeV}$, $K = 240\text{ MeV}$) + relativistic thermal hadron gas.
- `crossover` (`EOS_CROSSOVER_QGP`): Smooth QCD crossover interpolating between the nuclear mean-field hadron gas and a bag/lattice-inspired QGP EoS.
- `ideal` (`EOS_IDEAL_QGP`): Ultrarelativistic ideal gas $P = \varepsilon / 3$.

### 4. Continuous (Gradual) Freeze-Out (`include/freezeout.cuh`)
Enable with `--cfo` to smoothly decouple expanding, heated fluid elements into free-streaming particles throughout the evolution via an exact exponential integrator:
$$\Delta U_\alpha^{\text{emit}} = \left[1 - \exp\left(-\frac{\Gamma_{\text{esc}}}{\gamma_\alpha}\Delta t\right)\right] U_\alpha, \qquad \Gamma_{\text{esc}} = \Gamma_0 \, f_{\text{fo}}(\varepsilon_{\text{tot}}) \, g_{\text{th}}(\varepsilon_{\text{th}})$$
- The thermal gate $g_{\text{th}}(\varepsilon_{\text{th}})$ prevents cold uncollided spectator nuclei from freezing out before impact.
- Exact baryon number and 4-momentum conservation holds across hydro + decoupled matter ($U_{\text{hydro}} + U_{\text{fo}} = \text{const}$).
- Accumulates rapidity spectra ($dN_B/dy$, $dE/dy$), anisotropic flow ($v_1(y)$, $v_2(y)$), mean freeze-out time $\langle t_{\text{fo}} \rangle$, and transverse radius $\langle r_{T,\text{fo}} \rangle$ directly on GPU (`atomicAdd`), exporting to `output/freezeout_spectra.csv`.

### 5. Numerical & GPU Architecture
- **Structure-of-Arrays (SoA)** layout in `FluidSoA` for coalesced CUDA warp memory accesses.
- **HRSC Finite Volume**: 2nd-order **MUSCL-TVD** reconstruction (Minmod / MC limiters) + relativistic **HLLE** Riemann solver + **SSP-RK2** time integration.
- **Cancellation-free C2P solver** (`include/c2p.cuh`): Formulated in $\delta = E - |\mathbf{M}|$ so ultra-relativistic LHC cells ($\gamma > 1500$) recover $(\varepsilon, n, \mathbf{v})$ to high accuracy in `double` precision.
- **GPU Reductions**: Block-level shared-memory parallel reduction kernel for global conservation diagnostics (`diagnostics_reduce_kernel`).

---

## Project Structure

```
cuda-3fd-hydro/
├── CMakeLists.txt           # Auto-detects nvcc (CUDA) or falls back to C++17 CPU
├── Makefile                 # Direct make targets: cuda, test-cuda, cpu, test-cpu
├── include/
│   ├── cuda_compat.cuh      # CUDA / CPU-fallback macros & physical constants
│   ├── types.cuh            # Grid3D, FluidSoA, SimConfig, Diagnostics
│   ├── eos.cuh              # Unified EoS (Ideal QGP, Hadronic MF, Crossover QGP)
│   ├── c2p.cuh              # Cancellation-free relativistic C2P solver
│   ├── friction.cuh         # Relativistic 3FD friction & pairwise stability limiter
│   ├── riemann.cuh          # MUSCL-TVD + relativistic HLLE Riemann solver
│   ├── init_nuclei.cuh      # Boosted Woods-Saxon nuclei & experiment presets
│   └── solver.cuh           # MultiFluidSolver class & kernel launchers
├── src/
│   ├── kernels.cu           # CUDA __global__ kernels (init, RHS, RK2, BC, reductions)
│   ├── solver.cu            # Memory management, time loop, CSV slice export
│   └── main.cu              # CLI driver
└── tests/
    └── test_physics.cu      # 5 automated physics & conservation tests
```

---

## Building & Running

### On an NVIDIA GPU (CUDA)
```bash
# Using Makefile (adjust CUDA_ARCH e.g. sm_80 for A100, sm_86 for RTX 30xx, sm_89 for RTX 40xx, sm_90 for H100)
make cuda CUDA_ARCH=sm_80
make test-cuda CUDA_ARCH=sm_80

# Or using CMake
cmake -B build && cmake --build build -j
ctest --test-dir build --output-on-failure
```

### On CPU (macOS / Linux without `nvcc`)
```bash
make cpu
make test-cpu
```

---

## Experiment Presets & CLI Examples

| Preset | System | Energy | $\gamma_{\text{cm}}$ | Default EoS |
| :--- | :--- | :--- | :---: | :--- |
| `frib` | Sn+Sn ($A=124$) | $E_{\text{lab}} = 0.2\text{ AGeV}$ ($\sqrt{s_{NN}} \approx 1.97\text{ GeV}$) | 1.05 | `hadronic` |
| `hades` | Au+Au ($A=197$) | $E_{\text{lab}} = 1.23\text{ AGeV}$ ($\sqrt{s_{NN}} = 2.42\text{ GeV}$) | 1.29 | `hadronic` |
| `gsi` | Au+Au ($A=197$) | $E_{\text{lab}} = 10\text{ AGeV}$ ($\sqrt{s_{NN}} = 4.54\text{ GeV}$) | 2.42 | `crossover` |
| `rhic-bes` | Au+Au ($A=197$) | $\sqrt{s_{NN}} = 19.6\text{ GeV}$ | 10.4 | `crossover` |
| `rhic` | Au+Au ($A=197$) | $\sqrt{s_{NN}} = 200\text{ GeV}$ | 106.5 | `crossover` |
| `lhc` | Pb+Pb ($A=208$) | $\sqrt{s_{NN}} = 2760\text{ GeV}$ | 1470 | `crossover` |

```bash
# Run HADES Au+Au at 1.23 AGeV
./hydro3fd --preset hades --b 2.0 --steps 150

# Run GSI/FAIR CBM Au+Au at 10 AGeV with Continuous Freeze-Out
./hydro3fd --preset gsi --b 3.0 --steps 200 --cfo --eps-fo 0.25 --gamma-fo 0.5

# Run RHIC Au+Au at 200 GeV with Continuous Freeze-Out
./hydro3fd --preset rhic --nx 64 --nz 128 --steps 300 --cfo

# Run LHC Pb+Pb at 5.02 TeV
./hydro3fd --preset lhc --sqrts 5020 --nx 64 --nz 128 --steps 400
```

Reaction-plane ($y = 0$, $x\text{--}z$) snapshots are exported as CSV files in `output/xz_step_XXXX.csv`.
