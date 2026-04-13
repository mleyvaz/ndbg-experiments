"""
Generate Figure 1 and Figure 2 for the NDBG paper in ENGLISH.
Figure 1: RGB visualization of Phi(x)=(T,I,F) on Make Moons
Figure 2: (A) Correlation matrix T,I,F  (B) dN vs dEucl scatter
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.datasets import make_moons
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import pdist, squareform
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

# ============================================================
# TRAIN MODEL ON MAKE MOONS
# ============================================================
X, y = make_moons(n_samples=500, noise=0.22, random_state=42)
scaler = StandardScaler()
X_s = scaler.fit_transform(X)
clf = MLPClassifier(hidden_layer_sizes=(64, 32), activation='relu', max_iter=500, random_state=42)
clf.fit(X_s, y)

# ============================================================
# COMPUTE T, I, F ON A GRID
# ============================================================
h_step = 0.02
x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
xx, yy = np.meshgrid(np.arange(x_min, x_max, h_step), np.arange(y_min, y_max, h_step))
grid = np.c_[xx.ravel(), yy.ravel()]
grid_s = scaler.transform(grid)

proba = clf.predict_proba(grid_s)[:, 1]
T_grid = 2.0 * np.abs(proba - 0.5)

# Hessian (diagonal) for I
h = 0.06
kappa = np.sqrt(2)
I_grid = np.zeros(len(grid_s))
for j in range(2):
    e_j = np.zeros(2)
    e_j[j] = h
    f_plus = clf.predict_proba(grid_s + e_j)[:, 1]
    f_minus = clf.predict_proba(grid_s - e_j)[:, 1]
    hess_j = (f_plus - 2 * proba + f_minus) / (h ** 2)
    I_grid += hess_j ** 2
I_grid = np.minimum(1.0, np.sqrt(I_grid) / kappa)

# Adversarial for F (simplified)
epsilon = 0.15
F_grid = np.zeros(len(grid_s))
x_adv = grid_s.copy()
orig_class = (proba >= 0.5).astype(float)
for _ in range(8):
    f0 = clf.predict_proba(x_adv)[:, 1]
    for j in range(2):
        e_j = np.zeros(2)
        e_j[j] = 0.01
        f_j = clf.predict_proba(x_adv + e_j)[:, 1]
        grad_j = (f_j - f0) / 0.01
        x_adv[:, j] -= 0.01 * np.sign(grad_j) * (2 * orig_class - 1)

delta_norm = np.linalg.norm(x_adv - grid_s, axis=1)
F_grid = 1.0 - np.minimum(1.0, delta_norm / epsilon)

T_map = T_grid.reshape(xx.shape)
I_map = I_grid.reshape(xx.shape)
F_map = F_grid.reshape(xx.shape)

# ============================================================
# FIGURE 1: RGB MAP (R=F, G=T, B=I)
# ============================================================
fig1, ax1 = plt.subplots(1, 1, figsize=(10, 7), dpi=300)

rgb = np.zeros((*xx.shape, 3))
rgb[:, :, 0] = np.clip(F_map, 0, 1)   # R = F (adversarial)
rgb[:, :, 1] = np.clip(T_map, 0, 1)   # G = T (truth)
rgb[:, :, 2] = np.clip(I_map, 0, 1)   # B = I (indeterminacy)

ax1.imshow(rgb, extent=[x_min, x_max, y_min, y_max], origin='lower', aspect='auto')

# Overlay decision boundary
Z = clf.predict(grid_s).reshape(xx.shape)
ax1.contour(xx, yy, Z, levels=[0.5], colors='white', linewidths=2, linestyles='dashed')

# Scatter data points
ax1.scatter(X[y == 0, 0], X[y == 0, 1], c='white', edgecolors='black', s=15, alpha=0.5, linewidths=0.5)
ax1.scatter(X[y == 1, 0], X[y == 1, 1], c='white', edgecolors='black', s=15, alpha=0.5, linewidths=0.5, marker='^')

ax1.set_title(r'Neutrosophic Field $\Phi(x)=(T,I,F)$ — RGB: R=F, G=T, B=I', fontsize=14, fontweight='bold')
ax1.set_xlabel('Feature 1', fontsize=12)
ax1.set_ylabel('Feature 2', fontsize=12)

# Legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='green', label=r'Green: $\Omega_E$ (Euclidean, T-dominant)'),
    Patch(facecolor='red', label=r'Red/Magenta: $\Omega_A$ (Anti-Geometry, F-dominant)'),
    Patch(facecolor='blue', label=r'Blue/Purple: $\Omega_N$ (NeutroGeometry, I-dominant)'),
]
ax1.legend(handles=legend_elements, loc='lower left', fontsize=9, framealpha=0.9)

plt.tight_layout()
fig1.savefig('Figure1_NDBG_RGB_EN.png', dpi=300, bbox_inches='tight')
print('Saved: Figure1_NDBG_RGB_EN.png')
plt.close()

# ============================================================
# FIGURE 2: (A) Correlation matrix  (B) dN vs dEucl
# ============================================================

# Compute T,I,F on all data points (not grid)
X_data_s = scaler.transform(X)
proba_data = clf.predict_proba(X_data_s)[:, 1]
T_data = 2.0 * np.abs(proba_data - 0.5)

I_data = np.zeros(len(X))
for j in range(2):
    e_j = np.zeros(2)
    e_j[j] = h
    f_plus = clf.predict_proba(X_data_s + e_j)[:, 1]
    f_minus = clf.predict_proba(X_data_s - e_j)[:, 1]
    hess_j = (f_plus - 2 * proba_data + f_minus) / (h ** 2)
    I_data += hess_j ** 2
I_data = np.minimum(1.0, np.sqrt(I_data) / kappa)

x_adv_data = X_data_s.copy()
orig_class_data = (proba_data >= 0.5).astype(float)
for _ in range(8):
    f0 = clf.predict_proba(x_adv_data)[:, 1]
    for j in range(2):
        e_j = np.zeros(2)
        e_j[j] = 0.01
        f_j = clf.predict_proba(x_adv_data + e_j)[:, 1]
        grad_j = (f_j - f0) / 0.01
        x_adv_data[:, j] -= 0.01 * np.sign(grad_j) * (2 * orig_class_data - 1)
delta_data = np.linalg.norm(x_adv_data - X_data_s, axis=1)
F_data = 1.0 - np.minimum(1.0, delta_data / epsilon)

# Panel A: Correlation matrix
corr_matrix = np.corrcoef(np.column_stack([T_data, I_data, F_data]).T)

fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300, gridspec_kw={'width_ratios': [1, 1.3]})

im = ax2a.imshow(corr_matrix, cmap='RdYlGn', vmin=-1, vmax=1)
ax2a.set_xticks([0, 1, 2])
ax2a.set_yticks([0, 1, 2])
ax2a.set_xticklabels(['T', 'I', 'F'], fontsize=14, fontweight='bold')
ax2a.set_yticklabels(['T', 'I', 'F'], fontsize=14, fontweight='bold')
ax2a.set_title('A: T,I,F Correlation (Make Moons)', fontsize=13, fontweight='bold')

for i_r in range(3):
    for j_c in range(3):
        ax2a.text(j_c, i_r, f'{corr_matrix[i_r, j_c]:.3f}', ha='center', va='center',
                 fontsize=14, fontweight='bold',
                 color='white' if abs(corr_matrix[i_r, j_c]) > 0.5 else 'black')

plt.colorbar(im, ax=ax2a, fraction=0.046, pad=0.04)

# Panel B: dN vs dEucl
# Sample 500 random pairs
n_pairs = 500
idx = np.random.choice(len(X), size=(n_pairs, 2), replace=True)
idx = idx[idx[:, 0] != idx[:, 1]][:400]

d_eucl = np.array([np.linalg.norm(X_data_s[i] - X_data_s[j]) for i, j in idx])
# Normalize
d_eucl_norm = d_eucl / (d_eucl.max() + 1e-8)

# dN includes TIF weighting
tif_weight = np.array([
    np.sqrt((T_data[i] - T_data[j])**2 + (I_data[i] - I_data[j])**2 + (F_data[i] - F_data[j])**2)
    for i, j in idx
])
d_N = d_eucl_norm * (1 + tif_weight)
d_N_norm = d_N / (d_N.max() + 1e-8)

I_first = np.array([I_data[i] for i, j in idx])

sc = ax2b.scatter(d_eucl_norm, d_N_norm, c=I_first, cmap='coolwarm', s=15, alpha=0.7, edgecolors='none')
ax2b.plot([0, 1], [0, 1], 'k--', alpha=0.5, label=r'$d_N = d_{Eucl}$')
ax2b.set_xlabel('Normalized Euclidean Distance', fontsize=12)
ax2b.set_ylabel(r'Neutrosophic Distance $d_N$', fontsize=12)
ax2b.set_title(r'B: $d_N$ vs $d_{Eucl}$ — Epistemic Deformation', fontsize=13, fontweight='bold')
ax2b.legend(fontsize=10, loc='lower right')
cbar = plt.colorbar(sc, ax=ax2b, fraction=0.046, pad=0.04)
cbar.set_label('I of first point', fontsize=10)

plt.tight_layout()
fig2.savefig('Figure2_NDBG_Correlation_EN.png', dpi=300, bbox_inches='tight')
print('Saved: Figure2_NDBG_Correlation_EN.png')
plt.close()

print('\nDone — both figures generated in English.')
