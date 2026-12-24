"""Train the conditioning network of the Lieb and Yang-Yang families: python train_maps.py lieb|yy [rounds] [--force]

Members that were trained before are read from results/members_*.json; --force computes them again."""
import math, os, sys, time
from pathlib import Path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import torch
from equiquad import physics
from equiquad.parametric import train

LIEB = dict(build=physics.lieb, features=lambda lam: [math.log10(lam)], lo=[-6.0], hi=[2.0], sampler=lambda r: (10 ** r.uniform(-6, 2),), anchors=64, edge=True, hidden=16, focus=None)
YY = dict(build=physics.yangyang, features=lambda mu, c: [math.asinh(mu), math.log10(c), math.sqrt(max(mu, 0.0) / (2 * max(mu, 0.0) + 45))],
          lo=[math.asinh(-6.0), -2.0, 0.0], hi=[math.asinh(100.0), 2.0, 0.7], sampler=lambda r: (math.sinh(r.uniform(math.asinh(-6.0), math.asinh(100.0))), 10 ** r.uniform(-2, 2)), anchors=240, edge=False, hidden=24,
          focus=lambda r: (math.sinh(r.uniform(0, math.asinh(100.0))), 10 ** r.uniform(-2, -0.3)))
if __name__ == '__main__':
    fam, rounds = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4
    f = dict(lieb=LIEB, yy=YY)[fam]
    t = time.perf_counter()
    out = Path(__file__).parent / 'results'
    out.mkdir(exist_ok=True)
    if '--force' in sys.argv:
        (out / f'members_{fam}.json').unlink(missing_ok=True)
    save = lambda net, hist: torch.save(dict(state=net.state_dict(), hist=hist, seconds=time.perf_counter() - t), out / f'maps_{fam}.pt')
    train(f['build'], f['features'], f['sampler'], f['lo'], f['hi'], rounds=rounds, anchors=f['anchors'], edge=f['edge'], hidden=f['hidden'], focus=f['focus'], workers=20, save=save, cache=str(out / f'members_{fam}.json'),
          log=lambda s: print(f'{time.perf_counter() - t:6.1f}s {s}', flush=True))
