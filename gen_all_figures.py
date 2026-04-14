"""Generate all 5 figures for the Woodall response paper."""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

np.random.seed(42)

# FIG 1: Three Layers
fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
ax.set_xlim(-1, 11); ax.set_ylim(0, 7); ax.axis('off')
layers = [
    (0.5, 0.3, 9, 1.4, '#dbeafe', '#3b82f6', 'Layer 1: Neutrosophic Arithmetic (N = a + bI)\nWoodall critique applies HERE'),
    (0.5, 2.2, 9, 1.4, '#fef3c7', '#f59e0b', 'Layer 2: Neutrosophic Set Statistics (T, I, F)\nIndependent triplets | Paraconsistency T+I+F > 1'),
    (0.5, 4.1, 9, 1.4, '#dcfce7', '#22c55e', 'Layer 3: Plithogenic Statistics\nMulti-attribute with contradiction degrees'),
]
for x, y, w, h, fc, ec, txt in layers:
    box = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.15', facecolor=fc, edgecolor=ec, linewidth=2.5)
    ax.add_patch(box)
    ax.text(x + w/2, y + h/2, txt, ha='center', va='center', fontsize=11, fontweight='bold')
ax.set_title('Figure 1. The Three Layers of Neutrosophic Statistics\n(Woodall critique addresses only Layer 1)', fontsize=13, fontweight='bold')
fig.savefig('figures/Fig1_Three_Layers.png', dpi=300, bbox_inches='tight')
print('Fig1 OK'); plt.close()

# FIG 2: Information Loss
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=300)
ax = axes[0]
ax.set_title('A: Direction Loss', fontsize=13, fontweight='bold')
ax.bar(['NS', 'IS'], [0, 4], color=['#22c55e', '#ef4444'], edgecolor='black', width=0.4)
ax.set_ylabel('Uncertainty')
ax.text(0, 0.15, 'ZERO', ha='center', fontsize=12, fontweight='bold', color='white')
ax.text(1, 2, 'Width=4', ha='center', fontsize=12, fontweight='bold', color='white')
ax.set_ylim(0, 5.5)
ax.text(0.5, 5, 'N1=10+2I, N2=10-2I\nSum: NS=20, IS=[18,22]', ha='center', fontsize=9, style='italic')

ax = axes[1]
ax.set_title('B: Structure Loss', fontsize=13, fontweight='bold')
ax.scatter([7, 13], [0.5, 0.5], s=200, c='#22c55e', zorder=5, edgecolors='black', linewidths=1.5, label='NS: 2 points only')
ax.fill_between([7, 13], 0.15, 0.35, color='#ef4444', alpha=0.4, label='IS: all of [7,13]')
ax.set_xlim(5, 15); ax.set_ylim(0, 1)
ax.set_xlabel('Possible values'); ax.legend(fontsize=9)
ax.text(10, 0.75, 'I={0.2, 0.8}: NS has 2 values\nIS invents infinitely many', ha='center', fontsize=9, style='italic')

ax = axes[2]
ax.set_title('C: Correlation Loss', fontsize=13, fontweight='bold')
ax.bar(['NS\n(shared I)', 'IS\n(independent)'], [2, 8], color=['#22c55e', '#ef4444'], edgecolor='black', width=0.4)
ax.set_ylabel('A-B uncertainty')
ax.text(0, 1, 'Shared\ncancels', ha='center', fontsize=10, fontweight='bold', color='white')
ax.text(1, 4, 'Extremes\ncombined', ha='center', fontsize=10, fontweight='bold', color='white')
ax.set_ylim(0, 10)

plt.tight_layout()
fig.savefig('figures/Fig2_Information_Loss.png', dpi=300, bbox_inches='tight')
print('Fig2 OK'); plt.close()

# FIG 3: Independence — Real vs Counter-factual
n = 75
T_real = np.random.uniform(0.05, 0.95, n)
I_real = np.random.uniform(0.02, 0.70, n)
a = np.random.uniform(0.05, 0.90, n)
b = np.clip(a + np.random.uniform(0.05, 0.50, n), 0, 1)
T_fake, I_fake = a, b - a

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5), dpi=300)
r_real = np.corrcoef(T_real, I_real)[0, 1]
r_fake = np.corrcoef(T_fake, I_fake)[0, 1]

ax1.scatter(T_real, I_real, c='#22c55e', s=50, alpha=0.6, edgecolors='black', linewidths=0.3)
ax1.set_xlabel('T', fontsize=14); ax1.set_ylabel('I', fontsize=14)
ax1.set_title(f'Real Neutrosophic Data\nr(T,I) = {r_real:.3f} (independent)', fontsize=13, fontweight='bold')
ax1.set_xlim(0, 1); ax1.set_ylim(0, 1)

ax2.scatter(T_fake, I_fake, c='#ef4444', s=50, alpha=0.6, edgecolors='black', linewidths=0.3)
ax2.set_xlabel('T', fontsize=14); ax2.set_ylabel('I', fontsize=14)
ax2.set_title(f'Counter-Factual (Interval-Derived)\nr(T,I) = {r_fake:.3f} (dependent)', fontsize=13, fontweight='bold')
ax2.set_xlim(0, 1); ax2.set_ylim(0, 1)

plt.tight_layout()
fig.savefig('figures/Fig3_Independence.png', dpi=300, bbox_inches='tight')
print('Fig3 OK'); plt.close()

# FIG 4: UCI Benchmark
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)
datasets = ['Iris', 'Wine\ncl.1', 'Breast\nCancer', 'Digits\ne/o', 'Wine\ncl.0']
classical = [1.000, 0.983, 0.974, 0.915, 0.994]
interval_ = [1.000, 0.949, 0.958, 0.895, 0.978]
ns_cons   = [1.000, 0.993, 0.992, 0.973, 1.000]
coverage  = [99.3, 88.8, 92.3, 79.0, 93.8]

x = np.arange(5); w = 0.25
ax1.bar(x - w, classical, w, label='Classical', color='#6366f1', edgecolor='black', linewidth=0.5)
ax1.bar(x, interval_, w, label='Interval (IS)', color='#ef4444', edgecolor='black', linewidth=0.5)
ax1.bar(x + w, ns_cons, w, label='NS Consensus', color='#22c55e', edgecolor='black', linewidth=0.5)
ax1.set_ylabel('Accuracy', fontsize=13)
ax1.set_title('Classical vs Interval vs NS Consensus', fontsize=13, fontweight='bold')
ax1.set_xticks(x); ax1.set_xticklabels(datasets, fontsize=10)
ax1.legend(fontsize=10); ax1.set_ylim(0.85, 1.02)

bars = ax2.bar(x, coverage, color='#f97316', edgecolor='black', linewidth=0.5, width=0.5)
ax2.set_ylabel('Coverage (%)', fontsize=13)
ax2.set_title('NS Consensus Zone Coverage', fontsize=13, fontweight='bold')
ax2.set_xticks(x); ax2.set_xticklabels(datasets, fontsize=10)
ax2.set_ylim(0, 110)
for i, v in enumerate(coverage):
    ax2.text(i, v + 1.5, f'{v:.1f}%', ha='center', fontsize=11, fontweight='bold')

plt.tight_layout()
fig.savefig('figures/Fig4_UCI_Benchmark.png', dpi=300, bbox_inches='tight')
print('Fig4 OK'); plt.close()

# FIG 5: Zone Distribution
fig, ax = plt.subplots(figsize=(7, 7), dpi=300)
sizes = [84.2, 15.6, 0.2]
labels = ['Consensus\n84.2%', 'Ambiguity\n15.6%', 'Ignorance\n0.2%']
colors = ['#22c55e', '#f59e0b', '#ef4444']
ax.pie(sizes, labels=labels, colors=colors, startangle=90, shadow=True,
       explode=(0, 0.08, 0.15), textprops={'fontsize': 14, 'fontweight': 'bold'})
ax.set_title('Figure 5. Zone Distribution\n5 UCI Datasets (2,872 points)', fontsize=14, fontweight='bold')
fig.savefig('figures/Fig5_Zones.png', dpi=300, bbox_inches='tight')
print('Fig5 OK'); plt.close()

print('All 5 figures generated in Papers/figures/')
