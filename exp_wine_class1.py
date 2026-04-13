"""
NDBG experiment: Wine class 1 vs rest — the missing UCI dataset.
Replicates the same methodology as other UCI experiments in the paper:
5-fold stratified CV, MLP (64-32, ReLU), NDBG T,I,F zone classification.
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import numpy as np
from sklearn.datasets import load_wine, load_breast_cancer, load_digits
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from scipy.stats import wilcoxon, kruskal
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

def compute_tif(clf, X, scaler, h=0.06, epsilon=0.1, n_pgd=10, pgd_lr=0.01):
    """Compute T, I, F for each point using NDBG framework."""
    X_scaled = scaler.transform(X)
    proba = clf.predict_proba(X_scaled)[:, 1]

    # T: boundary distance
    T = 2.0 * np.abs(proba - 0.5)

    # I: Hessian curvature (diagonal, central differences)
    n, d = X_scaled.shape
    kappa = np.sqrt(d)
    I_vals = np.zeros(n)
    for i in range(n):
        hess_diag = np.zeros(d)
        for j in range(min(d, 30)):  # cap at 30 dims for speed
            e_j = np.zeros(d)
            e_j[j] = h
            x_plus = X_scaled[i] + e_j
            x_minus = X_scaled[i] - e_j
            f_plus = clf.predict_proba(x_plus.reshape(1, -1))[0, 1]
            f_minus = clf.predict_proba(x_minus.reshape(1, -1))[0, 1]
            f_center = proba[i]
            hess_diag[j] = (f_plus - 2 * f_center + f_minus) / (h ** 2)
        I_vals[i] = min(1.0, np.linalg.norm(hess_diag) / kappa)

    # F: adversarial radius (simplified PGD)
    F_vals = np.zeros(n)
    for i in range(n):
        x_adv = X_scaled[i].copy()
        orig_class = int(proba[i] >= 0.5)
        for _ in range(n_pgd):
            grad_est = np.zeros(d)
            f0 = clf.predict_proba(x_adv.reshape(1, -1))[0, 1]
            for j in range(min(d, 30)):
                e_j = np.zeros(d)
                e_j[j] = 0.01
                f_j = clf.predict_proba((x_adv + e_j).reshape(1, -1))[0, 1]
                grad_est[j] = (f_j - f0) / 0.01
            if orig_class == 1:
                x_adv = x_adv - pgd_lr * np.sign(grad_est)
            else:
                x_adv = x_adv + pgd_lr * np.sign(grad_est)
        delta_norm = np.linalg.norm(x_adv - X_scaled[i])
        F_vals[i] = 1.0 - min(1.0, delta_norm / epsilon)

    return T, I_vals, F_vals


def ndbg_classify(T, I, F):
    """NDBG confidence and abstention."""
    C = np.maximum(0, T - I - F)
    abstain = T <= (I + F)
    return C, abstain


def run_dataset(name, X, y, n_splits=5):
    """Run 5-fold CV with MLP baseline and NDBG."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    acc_mlp_folds = []
    acc_ndbg_folds = []
    tif_boundary = []
    coverage_vals = []

    for train_idx, test_idx in skf.split(X, y):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        clf = MLPClassifier(hidden_layer_sizes=(64, 32), activation='relu',
                           max_iter=500, random_state=42)
        clf.fit(X_train_s, y_train)

        # MLP baseline
        y_pred_mlp = clf.predict(X_test_s)
        acc_mlp = accuracy_score(y_test, y_pred_mlp)
        acc_mlp_folds.append(acc_mlp)

        # NDBG
        T, I, F = compute_tif(clf, X_test, scaler)
        C, abstain = ndbg_classify(T, I, F)

        # NDBG prediction: predict on non-abstained, abstain on the rest
        mask_predict = ~abstain
        if mask_predict.sum() > 0:
            y_pred_ndbg = clf.predict(X_test_s[mask_predict])
            acc_ndbg = accuracy_score(y_test[mask_predict], y_pred_ndbg)
            coverage = mask_predict.sum() / len(y_test)
        else:
            acc_ndbg = 0.0
            coverage = 0.0

        acc_ndbg_folds.append(acc_ndbg)
        coverage_vals.append(coverage)

        # T+I+F in boundary zone (T < 0.5)
        boundary_mask = T < 0.5
        if boundary_mask.sum() > 0:
            tif_sum = T[boundary_mask] + I[boundary_mask] + F[boundary_mask]
            tif_boundary.append(np.mean(tif_sum))

    acc_mlp_mean = np.mean(acc_mlp_folds)
    acc_mlp_std = np.std(acc_mlp_folds)
    acc_ndbg_mean = np.mean(acc_ndbg_folds)
    acc_ndbg_std = np.std(acc_ndbg_folds)
    gain = acc_ndbg_mean - acc_mlp_mean
    coverage_mean = np.mean(coverage_vals)

    try:
        stat, p_val = wilcoxon(acc_ndbg_folds, acc_mlp_folds, alternative='greater')
    except:
        p_val = 1.0

    tif_bnd = np.mean(tif_boundary) if tif_boundary else 0.0

    return {
        'name': name,
        'n': len(y),
        'd': X.shape[1],
        'acc_mlp': f'{acc_mlp_mean:.4f} [{acc_mlp_mean-acc_mlp_std:.3f},{acc_mlp_mean+acc_mlp_std:.3f}]',
        'acc_ndbg': f'{acc_ndbg_mean:.4f} [{acc_ndbg_mean-acc_ndbg_std:.3f},{acc_ndbg_mean+acc_ndbg_std:.3f}]',
        'gain': f'{gain*100:+.2f}pp',
        'wilcoxon_p': f'{p_val:.3f}' + ('*' if p_val < 0.05 else ' ns'),
        'coverage': f'{coverage_mean*100:.1f}%',
        'tif_boundary': f'{tif_bnd:.3f}',
        'acc_mlp_raw': acc_mlp_folds,
        'acc_ndbg_raw': acc_ndbg_folds,
    }


# ============================================================
# RUN ALL 5 DATASETS
# ============================================================

results = []

# 1. Breast Cancer Wisconsin
print("Running Breast Cancer...")
bc = load_breast_cancer()
r = run_dataset("Breast Cancer", bc.data, bc.target)
results.append(r)
print(f"  Done: MLP={r['acc_mlp']} NDBG={r['acc_ndbg']} gain={r['gain']}")

# 2. Wine class 1 vs rest (THE MISSING ONE)
print("Running Wine class 1 vs rest...")
wine = load_wine()
y_wine_bin = (wine.target == 1).astype(int)
r = run_dataset("Wine cl.1 vs rest", wine.data, y_wine_bin)
results.append(r)
print(f"  Done: MLP={r['acc_mlp']} NDBG={r['acc_ndbg']} gain={r['gain']}")

# 3. Digits even/odd
print("Running Digits even/odd...")
digits = load_digits()
y_digits_eo = (digits.target % 2 == 0).astype(int)
r = run_dataset("Digits even/odd", digits.data, y_digits_eo)
results.append(r)
print(f"  Done: MLP={r['acc_mlp']} NDBG={r['acc_ndbg']} gain={r['gain']}")

# 4. Wine class 0 (negative control)
print("Running Wine class 0 (neg ctrl)...")
y_wine0 = (wine.target == 0).astype(int)
r = run_dataset("Wine cl.0 (neg)", wine.data, y_wine0)
results.append(r)
print(f"  Done: MLP={r['acc_mlp']} NDBG={r['acc_ndbg']} gain={r['gain']}")

# 5. Digits 0 vs 1 (negative control)
print("Running Digits 0 vs 1 (neg ctrl)...")
mask_01 = np.isin(digits.target, [0, 1])
r = run_dataset("Digits 0v1 (neg)", digits.data[mask_01], digits.target[mask_01])
results.append(r)
print(f"  Done: MLP={r['acc_mlp']} NDBG={r['acc_ndbg']} gain={r['gain']}")

# Kruskal-Wallis across datasets
all_gains = [np.array(r['acc_ndbg_raw']) - np.array(r['acc_mlp_raw']) for r in results[:3]]
try:
    kw_stat, kw_p = kruskal(*all_gains)
except:
    kw_stat, kw_p = 0, 1.0

print(f"\nKruskal-Wallis: H={kw_stat:.3f}, p={kw_p:.3f}")

# Print formatted table
print("\n" + "="*120)
print(f"{'Dataset':<22} {'n':>5} {'d':>3} {'Acc MLP':<26} {'Acc NDBG':<26} {'Gain':>8} {'Wilcoxon':>12} {'Coverage':>10} {'TIF bnd':>8}")
print("-"*120)
for r in results:
    print(f"{r['name']:<22} {r['n']:>5} {r['d']:>3} {r['acc_mlp']:<26} {r['acc_ndbg']:<26} {r['gain']:>8} {r['wilcoxon_p']:>12} {r['coverage']:>10} {r['tif_boundary']:>8}")
print("-"*120)
print(f"Kruskal-Wallis across positive datasets: H={kw_stat:.3f}, p={kw_p:.3f}")
