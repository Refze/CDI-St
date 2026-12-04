import argparse, csv, os, sys, threading, time, tracemalloc
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from cdi_st import recon


class _Peak:
    # peak resident memory of this process during a block (psutil), else the peak of
    # Python/numpy allocations (tracemalloc), in MB above the level at entry
    def __enter__(self):
        try:
            import psutil
            self.p = psutil.Process(); self.base = self.p.memory_info().rss; self.peak = self.base
            self.run = True
            def poll():
                while self.run:
                    self.peak = max(self.peak, self.p.memory_info().rss); time.sleep(0.01)
            self.t = threading.Thread(target=poll, daemon=True); self.t.start()
            self.kind = 'rss'
        except ImportError:
            tracemalloc.start(); self.kind = 'tracemalloc'
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.seconds = time.perf_counter() - self.t0
        if self.kind == 'rss':
            self.run = False; self.t.join()
            self.peak = max(self.peak, self.p.memory_info().rss)
            self.mb = (self.peak - self.base) / 2 ** 20; self.total = self.peak / 2 ** 20
        else:
            self.mb = tracemalloc.get_traced_memory()[1] / 2 ** 20; tracemalloc.stop(); self.total = float('nan')


def _load(path):
    if path.endswith('.npz'):
        d = np.load(path)
        for k in ('diffraction', 'diffraction_volume'):
            if k in d: return np.asarray(d[k], np.float64)
        if 'amplitude' in d: return np.asarray(d['amplitude'], np.float64) ** 2
    raise ValueError(f"no diffraction volume in {path}")


def main():
    ap = argparse.ArgumentParser(description='Time and memory of random-start phasing versus a network start')
    ap.add_argument('input', help='.npz with a diffraction volume')
    ap.add_argument('--model', default=None, help='AutoPhase_NN checkpoint (.pt); skips part 2 if absent')
    ap.add_argument('--runs', type=int, default=5, help='random starts S')
    ap.add_argument('--recipe', default='HIO:300,RAAR:300,ER:100')
    ap.add_argument('--out', default='benchmark_hybrid.csv')
    a = ap.parse_args()
    data = _load(a.input)
    rows = []
    for s in range(a.runs):
        with _Peak() as m:
            rho, sup, errs = recon.retrieve(data, recipe=a.recipe, seed=s)
        rows.append(dict(method=f'random start {a.recipe}', run=s, seconds=round(m.seconds, 3),
                         peak_ram_MB=round(m.mb, 1), process_peak_MB=round(m.total, 1), memory=m.kind, R_final=round(float(errs[-1]), 5)))
        print(rows[-1])
    if a.model:
        from cdi_st.nn_autophase_infer import nn_only_infer
        with _Peak() as m:
            res = nn_only_infer(data.astype(np.float32), a.model, support_method='blob')
            rho, sup, errs = recon.retrieve(data, support=res.support > 0.5, recipe='ER:50',
                                            init=res.object_3d, sw_every=0)
        rows.append(dict(method='network + ER:50', run=0, seconds=round(m.seconds, 3),
                         peak_ram_MB=round(m.mb, 1), process_peak_MB=round(m.total, 1), memory=m.kind, R_final=round(float(errs[-1]), 5),
                         R_after_0=round(float(errs[0]), 5), R_after_10=round(float(errs[10]), 5),
                         R_after_50=round(float(errs[-1]), 5)))
        print(rows[-1])
    keys = ['method', 'run', 'seconds', 'peak_ram_MB', 'process_peak_MB', 'memory', 'R_final', 'R_after_0', 'R_after_10', 'R_after_50']
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in rows: w.writerow({k: r.get(k, '') for k in keys})
    print(f"saved {a.out}")


if __name__ == '__main__':
    main()
