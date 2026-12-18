import csv, glob, os
from collections import defaultdict
import numpy as np

def rows(p): return list(csv.DictReader(open(p, encoding='utf-8-sig')))
def show(p, n=3):
    rr = rows(p); print('\n###', p, 'rows', len(rr), 'cols', list(rr[0].keys()))
    for r in rr[:n]: print({k: r[k] for k in list(r)[:12]})

for p in ['zhao_bench_K8_fixed/bench.csv', 'zhao_bench_K8_fixed_repair/bench.csv', 'zhao_evalrepair_M24/bench.csv', 'zhao_evalrepair_M24/per_seed.csv',
          'zhao_sweepK_hi_fix_8/per_seed.csv', 'zhao_sweepK_hi_fix_8/seed_summary.csv', 'zhao_sweepK_hi_fix_8/bench.csv',
          'zhao_sweepK_fix_8/bench.csv', 'zhao_sweepK_fix_8/per_seed.csv', 'zhao_sens_p0_fix_0.005/bench.csv', 'zhao_sens_cmin_fix_200000/bench.csv']:
    show('results/' + p)

print('\n=== fixed repair bench ===')
for tag in ['zhao_bench_K8_fixed', 'zhao_bench_K8_fixed_repair']:
    print(tag)
    for r in sorted(rows(f'results/{tag}/bench.csv'), key=lambda r: -float(r['sum_c_mean'])):
        print(f"  {r['policy']:10s} sumc={float(r['sum_c_mean'])/1e7:.4f} std_step={float(r['sum_c_std'])/1e7:.3f} cmin={float(r['c_min_ok_rate']):.4f} rew={float(r['reward_mean']):+.3f} n={r['n_steps']}")

print('\n=== evalrepair ===')
for r in rows('results/zhao_evalrepair_M24/bench.csv'):
    print(r)
print('per_seed:')
for r in rows('results/zhao_evalrepair_M24/per_seed.csv'):
    print({k: r[k] for k in ['policy', 'seed', 'sum_c_mean', 'c_min_ok_rate'] if k in r})

print('\n=== hi_fix K per-seed stats (mean, std ddof=1, cmin mean/std, n) ===')
for p in sorted(glob.glob('results/zhao_sweepK_hi_fix_*/per_seed.csv'), key=lambda x: int(os.path.basename(os.path.dirname(x)).split('_')[-1])):
    tag = os.path.basename(os.path.dirname(p)); rr = rows(p); by = defaultdict(list)
    for r in rr: by[r['policy']].append((float(r['sum_c_mean'])/1e7, float(r['c_min_ok_rate'])))
    print(tag, len(rr), {k: (round(np.mean([a for a, b in v]), 3), round(np.std([a for a, b in v], ddof=1), 3), round(np.mean([b for a, b in v]), 3), round(np.std([b for a, b in v], ddof=1), 3)) for k, v in by.items()})
print('\n=== hi_fix K bench ===')
for p in sorted(glob.glob('results/zhao_sweepK_hi_fix_*/bench.csv'), key=lambda x: int(os.path.basename(os.path.dirname(x)).split('_')[-1])):
    rr = rows(p); tag = os.path.basename(os.path.dirname(p)); d = {r['policy']: (float(r['sum_c_mean'])/1e7, float(r['c_min_ok_rate']), r['n_steps']) for r in rr}
    print(tag, {k: (round(v[0], 3), round(v[1], 3), v[2]) for k, v in sorted(d.items())})
print('\n=== low fix K bench ===')
for p in sorted(glob.glob('results/zhao_sweepK_fix_*/bench.csv'), key=lambda x: int(os.path.basename(os.path.dirname(x)).split('_')[-1])):
    rr = rows(p); tag = os.path.basename(os.path.dirname(p)); d = {r['policy']: (float(r['sum_c_mean'])/1e7, float(r['c_min_ok_rate'])) for r in rr}
    print(tag, {k: (round(v[0], 3), round(v[1], 3)) for k, v in sorted(d.items())})
print('\n=== hi_fix v per-seed stats ===')
for p in sorted(glob.glob('results/zhao_sweepv_hi_fix_*/per_seed.csv'), key=lambda x: int(os.path.basename(os.path.dirname(x)).split('_')[-1])):
    tag = os.path.basename(os.path.dirname(p)); rr = rows(p); by = defaultdict(list)
    for r in rr: by[r['policy']].append((float(r['sum_c_mean'])/1e7, float(r['c_min_ok_rate'])))
    print(tag, len(rr), {k: (round(np.mean([a for a, b in v]), 3), round(np.std([a for a, b in v], ddof=1), 3), round(np.mean([b for a, b in v]), 3), round(np.std([b for a, b in v], ddof=1), 3)) for k, v in by.items()})
print('\n=== low fix v bench ===')
for p in sorted(glob.glob('results/zhao_sweepv_fix_*/bench.csv'), key=lambda x: int(os.path.basename(os.path.dirname(x)).split('_')[-1])):
    rr = rows(p); tag = os.path.basename(os.path.dirname(p)); d = {r['policy']: (float(r['sum_c_mean'])/1e7, float(r['c_min_ok_rate'])) for r in rr}
    print(tag, {k: (round(v[0], 3), round(v[1], 3)) for k, v in sorted(d.items())})
print('\n=== sensitivity ===')
for pfx, vals in [('zhao_sens_p0_fix_', '0.002 0.005 0.01 0.02'.split()), ('zhao_sens_cmin_fix_', '100000 200000 400000 800000'.split())]:
    for v in vals:
        rr = rows(f'results/{pfx}{v}/bench.csv')
        print(pfx + v, {r['policy']: (round(float(r['sum_c_mean'])/1e7, 3), round(float(r['c_min_ok_rate']), 4)) for r in sorted(rr, key=lambda r: -float(r['sum_c_mean']))})
print('\n=== sweeps dirs counts ===')
for pat in ['zhao_sweepK_hi_fix_*', 'zhao_sweepv_hi_fix_*', 'zhao_sweepK_fix_*', 'zhao_sweepv_fix_*']:
    print(pat, sorted(os.path.basename(x) for x in glob.glob('results/' + pat)))
