"""Runs every benchmark of the paper one after the other.

    python run_all.py                    # finished steps (results/done.json) are skipped, so an interrupted run continues
    python run_all.py --force [step ...] # computes the given steps again, or all of them"""
import json, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).parent
MARK = HERE / 'results' / 'done.json'
STEPS = {
    'tables': 'run_tables.py', 'stiff': 'run_stiff.py', 'population': 'run_population.py 1.0 --force', 'population_half': 'run_population.py 0.5 --force',
    'inverse': 'run_inverse.py', 'surface': 'run_surface.py', 'work': 'run_work.py', 'operators': 'run_operators.py', 'lieb': 'run_physics.py lieb', 'slab': 'run_physics.py slab', 'hfun': 'run_physics.py hfun',
    'ablation': 'run_physics.py ablation', 'train_lieb': 'train_maps.py lieb 2', 'train_yy': 'train_maps.py yy 5', 'eval_lieb': 'eval_maps.py lieb 120', 'eval_yy': 'eval_maps.py yy 120',
    'gas_map': 'run_gas.py map', 'gas_limits': 'run_gas.py limits', 'gas_dense': 'run_gas.py dense', 'gas_fit': 'run_gas.py fit', 'gas_outside': 'run_gas.py outside',
    'classical': 'run_validate.py classical', 'states': 'run_validate.py states', 'lieb_check': 'run_validate.py lieb', 'control_check': 'run_validate.py control',
    'gas_check': 'run_validate.py gas', 'parallel': 'run_validate.py parallel', 'adapted': 'check_adapted.py', 'slab_check': '../tests/check_slab.py', 'population_check': '../tests/check_population.py'}

PARTIAL = 'tables', 'train_lieb', 'train_yy'      # these steps store partial results as well

if __name__ == '__main__':
    MARK.parent.mkdir(exist_ok=True)
    done = json.loads(MARK.read_text()) if MARK.exists() else {}
    force = (sys.argv[2:] or list(STEPS)) if sys.argv[1:2] == ['--force'] else []
    for name in force or STEPS:
        if name in done and name not in force:
            print(name, 'finished before, skipped')
            continue
        t = time.time()
        with open(HERE / 'results' / f'{name}.log', 'w') as log:
            code = subprocess.run([sys.executable, '-W', 'ignore'] + STEPS[name].split() + ['--force'] * (name in force and name in PARTIAL), cwd=HERE, stdout=log, stderr=subprocess.STDOUT).returncode
        print(name, 'ok' if code == 0 else f'failed ({code})', f'{time.time() - t:.0f}s', flush=True)
        if code == 0:
            done[name] = round(time.time() - t)
            MARK.write_text(json.dumps(done))
