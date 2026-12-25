# Runs of the reference package

These scripts run the PINNIES package of A. A. Aghaei, M. M. Moghaddam, and K. Parand (Comput. Phys. Commun. 327 (2026) 110255)
on a few test problems, to compare errors and computing times on the same computer. The package itself is not included here.
To repeat the runs:

    git clone https://github.com/alirezaafzalaghaei/pinnies pinnies_upstream
    git -C pinnies_upstream checkout 4800718      # version of 8 August 2025, used in the paper
    pip install pykan tqdm
    python run_pinnies.py F1 mlp 200 42 32        # one run: problem, network, epochs, seed, precision

| Script | Purpose |
|---|---|
| `lieb_ref.py` | reference solutions of the Lieb equation for the error histories |
| `run_pinnies.py` | training runs with multilayer perceptrons and Kolmogorov-Arnold networks, 32 or 64 bit; `jobs.txt` lists all runs |
| `retime.py` | runs of Fig. 7, four at a time |
| `run_pinnies_2d.py` | the two-dimensional examples of the released notebook, 32 or 64 bit, stored on a grid for Fig. 3; `run_surfaces.sh` starts all of them |
| `run_adapted.py` | three runs for each of the nine adapted equations (`../benchmarks/ADAPTED.md`), output in `results/adapted.json` |
| `run_gaps.py` | three runs for each case without a published error: the population model with kappa < 0.1 and the delay problem, output in `results/gaps.json` |
| `step_time.py` | time of one L-BFGS step against the number of nodes, for Fig. 2(c) |
| `step_time_gpu.py` | the same step with two or four processor threads and on a graphics card, output in `step_time_gpu.txt` |
| `step_time_parallel.py` | the same step in one process and in four processes at the same time, output in `step_time_parallel.txt` |

Finished runs of `run_pinnies.py` and `run_pinnies_2d.py` are stored in `results/` and are skipped when the script is started again.
The `step_time*.py` scripts and `lieb_ref.py` always compute.
