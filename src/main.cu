#include "solver.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

using namespace hydro3fd;

static void print_usage(const char* prog) {
    printf("Usage: %s [options]\n", prog);
    printf("Options:\n");
    printf("  --preset <name>    Experiment preset: frib, hades, gsi, rhic-bes, rhic, lhc (default: hades)\n");
    printf("  --sqrts <GeV>      Override CM energy sqrt(s_NN) [GeV]\n");
    printf("  --elab <AGeV>      Override fixed-target lab kinetic energy [AGeV]\n");
    printf("  --b <fm>           Impact parameter b [fm]\n");
    printf("  --eos <type>       EoS: ideal, hadronic, crossover\n");
    printf("  --nx <N>           Override grid nx (sets ny=nx as well)\n");
    printf("  --nz <N>           Override grid nz\n");
    printf("  --steps <N>        Maximum number of timesteps\n");
    printf("  --tmax <fm/c>      Maximum evolution time [fm/c]\n");
    printf("  --no-friction      Disable inter-fluid friction (free-streaming 3-fluid test)\n");
    printf("  --cfo              Enable Continuous Freeze-Out (CFO) & spectra output\n");
    printf("  --eps-fo <val>     CFO midpoint energy density [GeV/fm^3]\n");
    printf("  --gamma-fo <val>   CFO asymptotic escape rate [fm^-1] (default: 0.5)\n");
    printf("  --out <dir>        Output directory for CSV slices & spectra (default: output)\n");
    printf("  --help             Show this help\n");
}

int main(int argc, char** argv) {
    std::string preset = "hades";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--preset") == 0 && i + 1 < argc) {
            preset = argv[++i];
        } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        }
    }

    SimConfig cfg = make_preset_config(preset);

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--preset") == 0 && i + 1 < argc) {
            ++i;
        } else if (std::strcmp(argv[i], "--sqrts") == 0 && i + 1 < argc) {
            cfg.sqrts_nn = std::atof(argv[++i]);
        } else if (std::strcmp(argv[i], "--elab") == 0 && i + 1 < argc) {
            cfg.sqrts_nn = sqrts_from_elab_kin(std::atof(argv[++i]));
        } else if (std::strcmp(argv[i], "--b") == 0 && i + 1 < argc) {
            cfg.impact_b = std::atof(argv[++i]);
        } else if (std::strcmp(argv[i], "--eos") == 0 && i + 1 < argc) {
            std::string e = argv[++i];
            if (e == "ideal") cfg.eos_type = EOS_IDEAL_QGP;
            else if (e == "hadronic") cfg.eos_type = EOS_HADRONIC_MF;
            else cfg.eos_type = EOS_CROSSOVER_QGP;
        } else if (std::strcmp(argv[i], "--nx") == 0 && i + 1 < argc) {
            int nxy = std::atoi(argv[++i]);
            Real Lx = cfg.grid.nx * cfg.grid.dx;
            Real Ly = cfg.grid.ny * cfg.grid.dy;
            cfg.grid.nx = nxy;
            cfg.grid.ny = nxy;
            cfg.grid.dx = Lx / nxy;
            cfg.grid.dy = Ly / nxy;
        } else if (std::strcmp(argv[i], "--nz") == 0 && i + 1 < argc) {
            int nz = std::atoi(argv[++i]);
            Real Lz = cfg.grid.nz * cfg.grid.dz;
            cfg.grid.nz = nz;
            cfg.grid.dz = Lz / nz;
        } else if (std::strcmp(argv[i], "--steps") == 0 && i + 1 < argc) {
            cfg.max_steps = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--tmax") == 0 && i + 1 < argc) {
            cfg.t_max = std::atof(argv[++i]);
        } else if (std::strcmp(argv[i], "--no-friction") == 0) {
            cfg.friction.enabled = false;
        } else if (std::strcmp(argv[i], "--cfo") == 0) {
            cfg.freezeout.enabled = true;
        } else if (std::strcmp(argv[i], "--eps-fo") == 0 && i + 1 < argc) {
            cfg.freezeout.eps_fo = std::atof(argv[++i]);
        } else if (std::strcmp(argv[i], "--gamma-fo") == 0 && i + 1 < argc) {
            cfg.freezeout.gamma_0 = std::atof(argv[++i]);
        } else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            cfg.out_dir = argv[++i];
        }
    }

    MultiFluidSolver solver(cfg);
    solver.init_collision();
    solver.run(true);

    return 0;
}
