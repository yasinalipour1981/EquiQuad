"""PINNIES runs shown in the time figure, four at a time on an otherwise idle machine; finished runs are skipped."""
import subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).parent
jobs = [l.split() for l in open(HERE / 'jobs.txt') if l.split()[0] in ('F3', 'V5', 'ID7', 'L0.1') and (l.split()[1], l.split()[4]) != ('kan', '64')]
with ThreadPoolExecutor(4) as pool:
    for j, r in zip(jobs, pool.map(lambda j: subprocess.run([sys.executable, '-W', 'ignore', str(HERE / 'run_pinnies.py')] + j, capture_output=True).returncode, jobs)):
        print(*j, 'ok' if r == 0 else r, flush=True)
