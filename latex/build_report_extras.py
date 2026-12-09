"""Build the extra final-report figures (artifact examples, processed-input
comparison, combined pipelines, reflection sweep). No inference is run.

Numeric figures read the committed results under mutual/results/. The two image
figures read the archived raw runs under outputs/mutual/ and need the local
self-collected and ACDC val106 runs (see mutual/DATA_SHARING_PIPELINE.md).
"""
from pathlib import Path
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'latex/figures/final'
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'pdf.fonttype': 42})
POS, NEG = '#008574', '#ad4b31'


def read(path):
    return json.loads(Path(path).read_text())


def run_dir(name):
    record = read(ROOT / f'mutual/results/{name}/metrics.json')
    return ROOT / record['run_directory']


def load(path):
    with Image.open(path) as im:
        return np.array(im.convert('RGB'))


# 1. Artifact examples: Original frames from the self-collected road clips.
SELF = run_dir('self_collected57')
ARTIFACTS = [
    ('video02_candidates__000002', '(a)'),
    ('video06_candidates__000002', '(b)'),
    ('video03_candidates__000048', '(c)'),
    ('video04_candidates__000043', '(d)'),
]
fig, axes = plt.subplots(1, 4, figsize=(3.4, 1.62))
fig.subplots_adjust(left=0, right=1, top=.88, bottom=0, wspace=.04)
for ax, (frame, title) in zip(axes, ARTIFACTS):
    ax.imshow(load(SELF / f'inputs/{frame}__original.png'))
    ax.set_title(title, fontsize=7, pad=2)
    ax.axis('off')
fig.savefig(OUT / 'artifact_examples.png', dpi=300, facecolor='white')
plt.close(fig)

# 2. Processed inputs for every single condition and both composition orders.
VAL = run_dir('acdc_val106')
COMB_SELF = sorted((ROOT / 'outputs/mutual/combined/full/self_collected57').glob('2*'))[-1]
COMB_VAL = sorted((ROOT / 'outputs/mutual/combined/full/acdc_val106').glob('2*'))[-1]
CONDITIONS = [('original', 'Original'), ('a_global', 'A: global'), ('b_local', 'B: local'),
              ('lb_half', 'Li-Brown 0.5'), ('lb_full', 'Li-Brown 1.0'),
              ('exposure_slot', 'Exposure-slot'), ('reflection_ai', 'RDNet'),
              ('exposure_then_reflection', 'B → LB 0.5'),
              ('reflection_then_exposure', 'LB 0.5 → B')]
ROWS = [  # frame, single-condition run, combined run, crop (y0, y1, x0, x1)
    ('video05_candidates__000004', SELF, COMB_SELF, (330, 870, 0, 720)),
    ('GOPR0351_frame_000033', VAL, COMB_VAL, (60, 1080, 280, 1640)),
]
fig, axes = plt.subplots(2, 9, figsize=(7.05, 1.86))
fig.subplots_adjust(left=0, right=1, top=.9, bottom=0, wspace=.03, hspace=.04)
for r, (frame, single, combined, (y0, y1, x0, x1)) in enumerate(ROWS):
    for c, (branch, label) in enumerate(CONDITIONS):
        base = combined if branch.endswith('exposure') or branch.endswith('reflection') else single
        pixels = load(base / f'inputs/{frame}__{branch}.png')[y0:y1, x0:x1]
        ax = axes[r, c]
        ax.imshow(pixels, aspect='auto')
        ax.axis('off')
        if r == 0:
            ax.set_title(label, fontsize=6.5, pad=3)
fig.savefig(OUT / 'processed_inputs.png', dpi=300, facecolor='white')
plt.close(fig)

# 3. Combined pipelines: change versus Original on val106 and the road frames.
tuned = read(ROOT / 'mutual/results/reflection_tuning/compose_summary.json')
LB, LBT, RDT = ('lb_lam50_thr0.05_it3_s0.5_gnone', 'lb_lam1000_thr0.1_it1_s0.75_gnone',
                'rd_sc0.875_s0.5_gnone')
PIPES = [('b_local', 'B only'),
         (f'cmp_ER_{LB}', 'B → LB 0.5'), (f'cmp_RE_{LB}', 'LB 0.5 → B'),
         (f'cmp_ER_{LBT}', 'B → tuned LB'), (f'cmp_RE_{LBT}', 'tuned LB → B'),
         (f'cmp_ER_{RDT}', 'B → tuned RDNet'), (f'cmp_RE_{RDT}', 'tuned RDNet → B')]
val_b = {r['branch']: float(r['delta_vs_original_pp'])
         for r in csv.DictReader(open(ROOT / 'mutual/results/combined/acdc_val106/summary.csv'))}
road_b = {r['branch']: float(r['delta_vs_original_pp'])
          for r in csv.DictReader(open(ROOT / 'mutual/results/combined/self_collected57/summary.csv'))
          if r['group'] == 'road_windshield'}


def delta(group, key):
    if key == 'b_local':
        return (val_b if group == 'acdc_val106' else road_b)['b_local']
    s = tuned['acdc_val106' if group == 'acdc_val106' else 'self57']['settings'][key]
    return s['acdc_val106' if group == 'acdc_val106' else 'road_windshield']['delta_pp']


fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.05), sharey=True, layout='constrained')
for ax, group, title in zip(axes, ('acdc_val106', 'road'),
                            ('ACDC val106', 'Own road 41*')):
    values = [delta(group, k) for k, _ in PIPES]
    ax.barh(np.arange(len(PIPES)), values, height=.6,
            color=[POS if v >= 0 else NEG for v in values])
    ax.axvline(0, color='#233643', lw=.8)
    ax.set_yticks(np.arange(len(PIPES)), [l for _, l in PIPES])
    ax.set_title(title, fontsize=7.5)
    ax.set_xlim(-2.4, 4.6)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.tick_params(axis='y', length=0, labelsize=7)
    ax.grid(axis='x', alpha=.15); ax.set_axisbelow(True)
    for y, v in enumerate(values):
        ax.text(v + (.1 if v >= 0 else -.1), y, f'{v:+.2f}', va='center', fontsize=6.5,
                ha='left' if v >= 0 else 'right')
    ax.set_xlabel('Δ mIoU vs. Original (pp)', fontsize=7)
axes[0].invert_yaxis()
fig.savefig(OUT / 'combined_changes.pdf')
plt.close(fig)

# 4. Reflection sweep: in-sample distribution and honest estimates.
rows = list(csv.DictReader(open(ROOT / 'mutual/results/reflection_tuning/self57_all_settings.csv')))
summary = read(ROOT / 'mutual/results/reflection_tuning/summary.json')
fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.85), layout='constrained',
                         gridspec_kw={'width_ratios': [1.15, 1]})
bins = np.arange(-30, 6, 1.5)
for method, color, label in (('li_brown', '#5b6bb2', 'Li-Brown'), ('rdnet', '#c48a1c', 'RDNet')):
    d = [float(r['road_delta_pp']) for r in rows if r['method'] == method]
    axes[0].hist(d, bins=bins, color=color, alpha=.75, label=f'{label} ({len(d)})')
axes[0].axvline(0, color='#233643', lw=.8)
axes[0].set_xlabel('Road Δ mIoU (pp), in-sample', fontsize=7)
axes[0].set_ylabel('Settings', fontsize=7)
axes[0].legend(fontsize=6, frameon=False, loc='upper left')
axes[0].set_title('240 settings', fontsize=7.5)
est = {'Li-Brown': [summary['best']['li_brown']['road_delta_pp'],
                    summary['leave_one_clip_out']['li_brown']['delta_pp'],
                    summary['acdc_val106'][LBT]['delta_pp']],
       'RDNet': [summary['best']['rdnet']['road_delta_pp'],
                 summary['leave_one_clip_out']['rdnet']['delta_pp'],
                 summary['acdc_val106'][RDT]['delta_pp']]}
x = np.arange(3)
for i, (name, vals) in enumerate(est.items()):
    bars = axes[1].bar(x + (i - .5) * .38, vals, width=.36,
                       color='#5b6bb2' if name == 'Li-Brown' else '#c48a1c', label=name)
    for b, v in zip(bars, vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v + (.15 if v >= 0 else -.15), f'{v:+.2f}',
                     ha='center', va='bottom' if v >= 0 else 'top', fontsize=5.5)
axes[1].axhline(0, color='#233643', lw=.8)
axes[1].set_xticks(x, ['Best\nin-sample', 'Leave-one-\nclip-out', 'ACDC\nval106'], fontsize=6)
axes[1].set_ylim(-3.4, 5.4)
axes[1].set_title('Selected setting', fontsize=7.5)
for ax in axes:
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(labelsize=6.5)
fig.savefig(OUT / 'reflection_sweep.pdf')
plt.close(fig)
print('wrote', sorted(p.name for p in OUT.iterdir()))
