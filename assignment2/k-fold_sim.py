import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.model_selection import KFold
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error

np.random.seed(42)

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.facecolor': 'white',
    'axes.facecolor': '#f9f9f7',
    'grid.color': '#e5e5e0',
    'grid.linewidth': 0.6,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
})

COLORS = {
    'train':  '#1D9E75',
    'val':    '#534AB7',
    'test':   '#D85A30',
    'avg':    '#2C2C2A',
    'noise':  '#BA7517',
    'fold':   ['#5E4BCC','#1D9E75','#D85A30','#BA7517','#A32D2D'],
}

# ─── Data ────────────────────────────────────────────────────────────────────
N = 80
X_raw = np.linspace(0, 2*np.pi, N)
y_true = np.sin(X_raw)
y_noisy = y_true + np.random.normal(0, 0.3, N)
X = X_raw.reshape(-1, 1)

K = 5
x_plot = np.linspace(0, 2*np.pi, 300).reshape(-1, 1)
kf = KFold(n_splits=K, shuffle=False)

# ─── FIGURE 1: Fold Visualization ────────────────────────────────────────────
fig1, axes = plt.subplots(K, 1, figsize=(13, 7), sharex=True)
fig1.suptitle(f'K-Fold Cross-Validation (k={K}) — every fold see all dataset',
              fontsize=13, fontweight='500', y=1.01)

fold_results = []
for fold_i, (train_idx, val_idx) in enumerate(kf.split(X)):
    ax = axes[fold_i]
    model = make_pipeline(PolynomialFeatures(3), LinearRegression())
    model.fit(X[train_idx], y_noisy[train_idx])

    y_pred_val = model.predict(X[val_idx])
    mse = mean_squared_error(y_noisy[val_idx], y_pred_val)
    fold_results.append(mse)

    # plot all points gray first
    ax.scatter(X_raw, y_noisy, color='#ccc', s=18, zorder=2, label='_')

    # train
    ax.scatter(X_raw[train_idx], y_noisy[train_idx],
               color=COLORS['train'], s=22, zorder=3, alpha=0.8,
               label='Training')
    # val
    ax.scatter(X_raw[val_idx], y_noisy[val_idx],
               color=COLORS['val'], s=40, zorder=4, marker='D',
               label='Validation')

    # prediction curve
    y_curve = model.predict(x_plot)
    ax.plot(x_plot, y_curve, color=COLORS['fold'][fold_i], lw=1.6,
            alpha=0.85, label=f'ĝ(x) fold {fold_i+1}')

    # true function
    ax.plot(x_plot, np.sin(x_plot), color='#2C2C2A', lw=1.2,
            ls='--', alpha=0.5, label='sin(x)')

    ax.set_ylabel(f'Fold {fold_i+1}', fontsize=10)
    ax.set_ylim(-2, 2)
    ax.grid(True)
    ax.text(0.99, 0.90, f'MSE = {mse:.4f}',
            transform=ax.transAxes, ha='right', va='top',
            fontsize=9, family='monospace',
            bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8, ec='#ccc'))

    if fold_i == 0:
        ax.legend(fontsize=8, loc='upper left', ncol=4)

axes[-1].set_xlabel('x')
fig1.tight_layout()
fig1.savefig('/Users/naratip/coding univercity/Machine-learning69/assignment2/kfold_folds.png', dpi=130, bbox_inches='tight')
plt.close(fig1)
print("Saved kfold_folds.png")

# ─── FIGURE 2: MSE per fold + average ────────────────────────────────────────
fig2, axes2 = plt.subplots(1, 3, figsize=(14, 5))
fig2.suptitle('K-Fold CV — ผลการประเมิน MSE แต่ละ Fold', fontsize=13, fontweight='500')

# subplot 1: bar chart MSE per fold
ax = axes2[0]
bars = ax.bar(range(1, K+1), fold_results,
              color=COLORS['fold'], edgecolor='white', linewidth=0.8, alpha=0.9)
ax.axhline(np.mean(fold_results), color='#A32D2D', lw=2, ls='--',
           label=f'Mean = {np.mean(fold_results):.4f}')
ax.fill_between([0.4, K+0.6],
                np.mean(fold_results)-np.std(fold_results),
                np.mean(fold_results)+np.std(fold_results),
                color='#A32D2D', alpha=0.08, label=f'±1 std = {np.std(fold_results):.4f}')
for bar, mse in zip(bars, fold_results):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.001,
            f'{mse:.4f}', ha='center', va='bottom', fontsize=9, family='monospace')
ax.set_xlabel('Fold'); ax.set_ylabel('MSE')
ax.set_title('MSE แต่ละ fold', fontweight='500')
ax.set_xticks(range(1, K+1))
ax.legend(fontsize=9); ax.grid(True, axis='y')
ax.set_ylim(0, max(fold_results)*1.25)

# subplot 2: degree comparison across different polynomial degrees
ax2 = axes2[1]
degrees = [1, 2, 3, 5, 8, 12]
deg_means, deg_stds = [], []

for deg in degrees:
    errs = []
    for tr, va in kf.split(X):
        m = make_pipeline(PolynomialFeatures(deg), LinearRegression())
        m.fit(X[tr], y_noisy[tr])
        errs.append(mean_squared_error(y_noisy[va], m.predict(X[va])))
    deg_means.append(np.mean(errs))
    deg_stds.append(np.std(errs))

deg_means = np.array(deg_means)
deg_stds  = np.array(deg_stds)

ax2.errorbar(degrees, deg_means, yerr=deg_stds,
             marker='o', ms=7, lw=2, color='#5E4BCC',
             ecolor='#AFA9EC', elinewidth=1.5, capsize=5, label='CV MSE ± std')
ax2.fill_between(degrees, deg_means-deg_stds, deg_means+deg_stds,
                 alpha=0.12, color='#5E4BCC')

best_deg = degrees[np.argmin(deg_means)]
ax2.axvline(best_deg, color='#1D9E75', lw=1.5, ls='--',
            label=f'Best degree = {best_deg}')
ax2.set_xlabel('Polynomial degree')
ax2.set_ylabel('CV MSE')
ax2.set_title('Bias-Variance tradeoff ผ่าน CV', fontweight='500')
ax2.legend(fontsize=9); ax2.grid(True)
ax2.set_xticks(degrees)

# subplot 3: different k values
ax3 = axes2[2]
k_vals = [2, 3, 5, 10, 20, 40]
k_means, k_stds = [], []

for kv in k_vals:
    kf_v = KFold(n_splits=kv, shuffle=False)
    errs = []
    model_fixed = make_pipeline(PolynomialFeatures(3), LinearRegression())
    for tr, va in kf_v.split(X):
        model_fixed.fit(X[tr], y_noisy[tr])
        errs.append(mean_squared_error(y_noisy[va], model_fixed.predict(X[va])))
    k_means.append(np.mean(errs))
    k_stds.append(np.std(errs))

k_means = np.array(k_means)
k_stds  = np.array(k_stds)

ax3.errorbar(k_vals, k_means, yerr=k_stds,
             marker='s', ms=7, lw=2, color='#D85A30',
             ecolor='#F0997B', elinewidth=1.5, capsize=5, label='CV MSE ± std')
ax3.fill_between(k_vals, k_means-k_stds, k_means+k_stds,
                 alpha=0.12, color='#D85A30')
ax3.set_xlabel('k (number of folds)')
ax3.set_ylabel('CV MSE')
ax3.set_title('ผลกระทบของการเลือก k', fontweight='500')
ax3.legend(fontsize=9); ax3.grid(True)
ax3.set_xticks(k_vals)

fig2.tight_layout()
fig2.savefig('/Users/naratip/coding univercity/Machine-learning69/assignment2/kfold_analysis.png', dpi=130, bbox_inches='tight')
plt.close(fig2)
print("Saved kfold_analysis.png")

# ─── FIGURE 3: Prediction vs Truth ───────────────────────────────────────────
fig3, axes3 = plt.subplots(1, 2, figsize=(13, 5))
fig3.suptitle('เปรียบเทียบ Prediction ทุก Fold vs ฟังก์ชันจริง sin(x)',
              fontsize=13, fontweight='500')

ax_l, ax_r = axes3

ax_l.scatter(X_raw, y_noisy, color='#aaa', s=20, alpha=0.6, label='Data (noisy)', zorder=2)
ax_l.plot(x_plot, np.sin(x_plot), color='#2C2C2A', lw=2.5, label='sin(x) จริง', zorder=5)

all_preds = np.zeros((K, len(x_plot)))
for fold_i, (train_idx, val_idx) in enumerate(kf.split(X)):
    m = make_pipeline(PolynomialFeatures(3), LinearRegression())
    m.fit(X[train_idx], y_noisy[train_idx])
    pred = m.predict(x_plot)
    all_preds[fold_i] = pred
    ax_l.plot(x_plot, pred, color=COLORS['fold'][fold_i],
              lw=1.2, alpha=0.55, ls='--', label=f'Fold {fold_i+1}')

avg_pred = all_preds.mean(axis=0)
ax_l.plot(x_plot, avg_pred, color='#A32D2D', lw=2.5,
          label='Average prediction', zorder=6)
ax_l.set_xlabel('x'); ax_l.set_ylabel('y')
ax_l.set_title('Prediction แต่ละ fold', fontweight='500')
ax_l.legend(fontsize=8, ncol=2); ax_l.grid(True)

# residual plot
residuals = avg_pred.flatten() - np.sin(x_plot).flatten()
ax_r.plot(x_plot, np.zeros_like(x_plot), color='#2C2C2A', lw=1, ls='--', alpha=0.4)
ax_r.fill_between(x_plot.flatten(), residuals, 0,
                  where=residuals>=0, color='#D85A30', alpha=0.4, label='Over-predict')
ax_r.fill_between(x_plot.flatten(), residuals, 0,
                  where=residuals<0,  color='#5E4BCC', alpha=0.4, label='Under-predict')
ax_r.plot(x_plot, residuals, color='#A32D2D', lw=1.5)
ax_r.set_xlabel('x'); ax_r.set_ylabel('Residual (ĝ_avg − f)')
ax_r.set_title('Residual ของ Average Prediction', fontweight='500')
ax_r.legend(fontsize=9); ax_r.grid(True)

fig3.tight_layout()
fig3.savefig('/Users/naratip/coding univercity/Machine-learning69/assignment2/kfold_predictions.png', dpi=130, bbox_inches='tight')
plt.close(fig3)
print("Saved kfold_predictions.png")

# ─── Summary print ───────────────────────────────────────────────────────────
print("\n" + "="*50)
print("K-FOLD CV SUMMARY (k=5, degree=3 polynomial)")
print("="*50)
for i, mse in enumerate(fold_results, 1):
    print(f"  Fold {i}: MSE = {mse:.4f}")
print(f"  {'─'*30}")
print(f"  Mean ± Std = {np.mean(fold_results):.4f} ± {np.std(fold_results):.4f}")
print(f"  Best degree by CV: {best_deg}")