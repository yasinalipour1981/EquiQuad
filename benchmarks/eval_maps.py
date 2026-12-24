"""Test of the conditioning network on unseen parameters: python eval_maps.py lieb|yy [n]"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, '..'), HERE]
import numpy as np, torch
from train_maps import LIEB, YY
from equiquad.parametric import MapNetwork, member
RES = Path(HERE) / 'results'


def load(fam):
    f = dict(lieb=LIEB, yy=YY)[fam]
    d = torch.load(RES / f'maps_{fam}.pt', weights_only=False)
    net = MapNetwork(f['lo'], f['hi'], d['state']['net.0.weight'].shape[0], edge=f['edge']); net.load_state_dict(d['state'])
    return f, net, d


def one(job):
    torch.set_num_threads(1)
    fam, p, N = job
    f, net, _ = load(fam)
    th = net(torch.tensor([f['features'](*p)], dtype=torch.float64))[0].detach()
    out = dict(p=p)
    for name, n in (('net', member(f['build'], p, th, N)), ('none', f['build'](*p, N=N).fit_sources())):
        try:
            n.finalize(); c = n.error_estimate(); out[name] = [c['residual'] / c['size'], c['estimate'] / c['size']]
        except RuntimeError:
            out[name] = [float('nan')] * 2
    return out


if __name__ == '__main__':
    fam, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 200
    f, net, d = load(fam)
    rng = np.random.default_rng(12345)
    P = [f['sampler'](rng) for _ in range(n)]
    out = {}
    with ProcessPoolExecutor(12) as pool:
        for N in (36, 54, 81):
            R = list(pool.map(one, [(fam, p, N) for p in P]))
            out[N] = R
            for k in ('none', 'net'):
                e = np.array([r[k][1] for r in R]); e[~np.isfinite(e)] = 1e9
                w = R[int(e.argmax())]
                print(f"{fam} N={N} {k:5s} relative estimate: median {np.median(e):.1e}, 90% {np.quantile(e, .9):.1e}, worst {e.max():.1e} at {tuple(float('%.3g' % a) for a in w['p'])}", flush=True)
    (RES / f'eval_{fam}.json').write_text(json.dumps(dict(result=out, train_seconds=d['seconds'], hist=d['hist'])))
