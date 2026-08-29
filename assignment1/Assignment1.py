"""
Bias-Variance Analysis: Analytical + Simulation
Models: Constant | Linear | Line through Origin
Targets: sin(πx), x²   (samples from U[-1,1])
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import integrate

np.random.seed(42)
N_SIM     = 10_000
N_SAMPLES = 2

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.labelsize': 11, 'axes.titlesize': 12,
    'figure.facecolor': 'white', 'axes.facecolor': '#f8f8f8',
    'grid.color': '#e0e0e0', 'grid.linewidth': 0.6,
})

COLORS = {'constant': '#5E4BCC', 'linear': '#1D9E75', 'origin': '#D85A30',
          'target': '#2C2C2A', 'avg': '#A32D2D'}

x_eval = np.linspace(-1, 1, 300)

# ══════════════════════════════════════════════════════════════════
# NORMAL EQUATION MODEL FITTERS
# ══════════════════════════════════════════════════════════════════

def fit_constant(X, y):
    c = np.mean(y)
    return lambda x: np.full_like(np.asarray(x, float), c)

def fit_linear(X, y):
    A = np.column_stack([np.ones_like(X), X])
    w = np.linalg.lstsq(A, y, rcond=None)[0]
    return lambda x: w[0] + w[1] * np.asarray(x, float)

def fit_origin(X, y):
    b = np.dot(X, y) / np.dot(X, X)
    return lambda x: b * np.asarray(x, float)

MODELS = {'constant': fit_constant, 'linear': fit_linear, 'origin': fit_origin}
MLABEL = {'constant': 'Constant  ĝ=c',
          'linear':   'Linear  ĝ=a+bx',
          'origin':   'Origin  ĝ=bx'}

# ══════════════════════════════════════════════════════════════════
# ANALYTICAL BIAS² / VARIANCE  (closed-form integrals)
# ══════════════════════════════════════════════════════════════════

def analytical_results(target_fn, noise_std=0.0):
    """
    All integrals over U[-1,1], m=2 samples.

    CONSTANT MODEL: ĝ(x) = (y1+y2)/2
      g_bar(x) = E[ĝ] = E_X[f(X)]  (same constant for all x)
      Bias²    = E_x[(g_bar - f(x))²]
      Var      = E_x[Var[ĝ(x)]]
               = E_x[ (σ²_f + σ²_noise) / 2 ]   (mean of 2 iid rvs)

    ORIGIN MODEL: ĝ(x) = b̄·x   where  b̄ = E[Σxy/Σx²]
      Because E[Σxy/Σx²] is not linear we use E_X[f(X)·X] / E[X²]
      (approximation valid in expectation when X₁≠X₂ almost surely)
      g_bar(x) ≈ b̄·x ,  b̄ = E[f(X)X] / E[X²]
    """
    res = {}

    # — shared integrals —
    Ef  = integrate.quad(lambda x: 0.5*target_fn(x),           -1, 1)[0]   # E[f]
    Ef2 = integrate.quad(lambda x: 0.5*target_fn(x)**2,        -1, 1)[0]   # E[f²]
    Ex2 = integrate.quad(lambda x: 0.5*x**2,                   -1, 1)[0]   # E[X²] = 1/3
    Efx = integrate.quad(lambda x: 0.5*target_fn(x)*x,         -1, 1)[0]   # E[f(X)X]
    Vf  = Ef2 - Ef**2                                                         # Var[f(X)]

    # ── CONSTANT ─────────────────────────────────────────────────
    g_bar_c = Ef    # the expected constant = mean of f over U[-1,1]
    bias2_c = integrate.quad(
        lambda x: 0.5*(g_bar_c - target_fn(x))**2, -1, 1)[0]
    # Var[ĝ(x)] = Var[(y1+y2)/2] = (Vf + noise²)/2  (same for every x)
    var_c   = (Vf + noise_std**2) / 2.0

    res['constant'] = {'bias2': bias2_c, 'variance': var_c,
                       'noise': noise_std**2,
                       'expected_err': bias2_c + var_c + noise_std**2,
                       'g_bar_fn': lambda x: np.full_like(np.asarray(x,float), g_bar_c)}

    # ── ORIGIN  ĝ = b*x ──────────────────────────────────────────
    # E[b] where b = Σf(Xi)Xi / ΣXi² — by linearity of expectation
    # for m=2: b = (f(x1)x1 + f(x2)x2)/(x1²+x2²)
    # E[b] ≈ Efx/Ex2  (exact when numerator/denominator independent → approx)
    b_bar = Efx / Ex2
    bias2_o = integrate.quad(
        lambda x: 0.5*(b_bar*x - target_fn(x))**2, -1, 1)[0]
    # Var[ĝ(x)] = x²·Var[b]  (need E[b²] via simulation for exactness)
    # We use simulation-estimated var here; see note in output
    res['origin'] = {'bias2': bias2_o, 'variance': None,
                     'noise': noise_std**2,
                     'expected_err': None,
                     'g_bar_fn': lambda x: b_bar * np.asarray(x, float)}

    # ── LINEAR  ĝ = a + bx ───────────────────────────────────────
    # For uniform X, E[a] = E[f] - E[b]*E[X] = Ef  (E[X]=0)
    # E[b] = Cov[f(X),X]/Var[X] = Efx / (1/3)  (since E[X]=0, Var[X]=1/3)
    b_bar_l = Efx / Ex2
    a_bar_l = Ef - b_bar_l * 0.0   # E[X]=0
    bias2_l = integrate.quad(
        lambda x: 0.5*(a_bar_l + b_bar_l*x - target_fn(x))**2, -1, 1)[0]
    res['linear'] = {'bias2': bias2_l, 'variance': None,
                     'noise': noise_std**2,
                     'expected_err': None,
                     'g_bar_fn': lambda x: a_bar_l + b_bar_l*np.asarray(x,float)}

    return res

# ══════════════════════════════════════════════════════════════════
# SIMULATION
# ══════════════════════════════════════════════════════════════════

def simulation_results(target_fn, noise_std=0.0):
    sim = {}
    for key, fit_fn in MODELS.items():
        preds = np.zeros((N_SIM, len(x_eval)))
        for i in range(N_SIM):
            Xs = np.random.uniform(-1, 1, N_SAMPLES)
            ys = target_fn(Xs) + np.random.normal(0, noise_std, N_SAMPLES)
            preds[i] = fit_fn(Xs, ys)(x_eval)
        avg  = preds.mean(axis=0)
        fval = target_fn(x_eval)
        bias2 = np.mean((avg - fval)**2)
        var   = np.mean(np.var(preds, axis=0))
        sim[key] = {'preds': preds, 'avg': avg,
                    'bias2': bias2, 'variance': var,
                    'noise': noise_std**2,
                    'expected_err': bias2 + var + noise_std**2}
    return sim

# ══════════════════════════════════════════════════════════════════
# LEARNING CURVES
# ══════════════════════════════════════════════════════════════════

def learning_curve(target_fn, noise_std=0.0, n_trials=300):
    m_vals  = [2, 5, 10, 20, 50, 100, 200, 500]
    X_test  = np.linspace(-1, 1, 200)
    y_test  = target_fn(X_test)
    curves  = {k: {'train': [], 'test': []} for k in MODELS}

    for m in m_vals:
        for key, fit_fn in MODELS.items():
            tr_errs, te_errs = [], []
            for _ in range(n_trials):
                Xs = np.random.uniform(-1, 1, m)
                ys = target_fn(Xs) + np.random.normal(0, noise_std, m)
                fn = fit_fn(Xs, ys)
                tr_errs.append(np.mean((fn(Xs) - ys)**2))
                te_errs.append(np.mean((fn(X_test) - y_test)**2))
            curves[key]['train'].append(np.mean(tr_errs))
            curves[key]['test'].append( np.mean(te_errs))
    return m_vals, curves

# ══════════════════════════════════════════════════════════════════
# RUN
# ══════════════════════════════════════════════════════════════════

targets = {
    'sin': (lambda x: np.sin(np.pi*x), r'$\sin(\pi x)$'),
    'x2':  (lambda x: x**2,            r'$x^2$'),
}

all_results = {}
for tkey, (tfn, tlbl) in targets.items():
    all_results[tkey] = {
        'fn': tfn, 'lbl': tlbl,
        'an':   analytical_results(tfn, 0.0),
        'an_n': analytical_results(tfn, 0.5),
        'sim':  simulation_results(tfn, 0.0),
        'sim_n':simulation_results(tfn, 0.5),
    }

# ══════════════════════════════════════════════════════════════════
# FIGURE 1 & 2 — Prediction Visualizations
# ══════════════════════════════════════════════════════════════════

def plot_predictions(tfn, tlbl, sim, an, title, fname):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(title, fontsize=13, fontweight='500')
    fvals = tfn(x_eval)

    for ax, key in zip(axes, ['constant', 'linear', 'origin']):
        s = sim[key]
        a = an[key]
        c = COLORS[key]

        # faint sample curves
        idx = np.random.choice(N_SIM, 40, replace=False)
        for i in idx:
            ax.plot(x_eval, s['preds'][i], color=c, alpha=0.06, lw=0.8)

        ax.plot(x_eval, fvals,   color=COLORS['target'], lw=2.2, label='f(x)', zorder=6)
        ax.plot(x_eval, s['avg'], color=COLORS['avg'],   lw=2,  ls='--', label='Sim ĝ̄(x)', zorder=7)
        if a['g_bar_fn'] is not None:
            ax.plot(x_eval, a['g_bar_fn'](x_eval), color='#185FA5', lw=1.5,
                    ls=':', label='Ana ĝ̄(x)', zorder=8)

        an_b2 = f"{a['bias2']:.4f}"
        an_var = f"{a['variance']:.4f}" if a['variance'] is not None else "N/A*"
        txt = (f"── Simulation ──\n"
               f"Bias²   = {s['bias2']:.4f}\n"
               f"Var     = {s['variance']:.4f}\n"
               f"E[err]  = {s['expected_err']:.4f}\n"
               f"── Analytical ──\n"
               f"Bias²   = {an_b2}\n"
               f"Var     = {an_var}")
        ax.text(0.02, 0.97, txt, transform=ax.transAxes, va='top',
                fontsize=8, family='monospace',
                bbox=dict(boxstyle='round,pad=0.4', fc='white', alpha=0.88, ec='#ccc'))

        ax.set_xlim(-1.1, 1.1); ax.set_ylim(-2.2, 2.2)
        ax.set_title(MLABEL[key], fontweight='500')
        ax.set_xlabel('x'); ax.set_ylabel('y')
        ax.legend(fontsize=8, loc='lower right'); ax.grid(True)

    fig.tight_layout()
    fig.savefig(fname, dpi=130, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved {fname}")

for tkey, data in all_results.items():
    plot_predictions(
        data['fn'], data['lbl'],
        data['sim'], data['an'],
        f"Bias-Variance (No Noise) — f(x) = {data['lbl']}",
        f"/mnt/user-data/outputs/fig_{tkey}_no_noise.png"
    )
    plot_predictions(
        data['fn'], data['lbl'],
        data['sim_n'], data['an_n'],
        f"Bias-Variance (Noise σ=0.5) — f(x) = {data['lbl']}",
        f"/mnt/user-data/outputs/fig_{tkey}_noise.png"
    )

# ══════════════════════════════════════════════════════════════════
# FIGURE 3 — Learning Curves
# ══════════════════════════════════════════════════════════════════

fig3, axes3 = plt.subplots(2, 4, figsize=(20, 9))
fig3.suptitle('Learning Curves — Test MSE vs Training Set Size\n'
              '(averaged over 300 trials)', fontsize=13, fontweight='500')

configs = [
    ('sin', 0.0, 'sin(πx) — No Noise'),
    ('sin', 0.5, 'sin(πx) — Noise σ=0.5'),
    ('x2',  0.0, 'x² — No Noise'),
    ('x2',  0.5, 'x² — Noise σ=0.5'),
]

for col, (tkey, ns, title) in enumerate(configs):
    tfn = all_results[tkey]['fn']
    m_vals, lc = learning_curve(tfn, noise_std=ns)

    ax_tr = axes3[0, col]
    ax_te = axes3[1, col]

    for key in ['constant', 'linear', 'origin']:
        ax_tr.plot(m_vals, lc[key]['train'], marker='o', ms=4,
                   color=COLORS[key], label=MLABEL[key].split()[0])
        ax_te.plot(m_vals, lc[key]['test'],  marker='s', ms=4,
                   color=COLORS[key], label=MLABEL[key].split()[0], ls='--')

    for ax, sub in zip([ax_tr, ax_te], ['Train MSE', 'Test MSE']):
        ax.set_xscale('log')
        ax.set_xlabel('m (training samples)')
        ax.set_ylabel('MSE')
        ax.set_title(f'{title}\n{sub}', fontweight='500', fontsize=10)
        ax.legend(fontsize=8); ax.grid(True)

fig3.tight_layout()
fig3.savefig('/mnt/user-data/outputs/fig_learning_curves.png', dpi=130, bbox_inches='tight')
plt.close(fig3)
print("Saved fig_learning_curves.png")

# ══════════════════════════════════════════════════════════════════
# FIGURE 4 — Summary Grouped Bar
# ══════════════════════════════════════════════════════════════════

fig4, axes4 = plt.subplots(1, 4, figsize=(18, 5))
fig4.suptitle('Bias² vs Variance Summary (Simulation)', fontsize=13, fontweight='500')

plot_configs = [
    ('sin', 'sim',   'sin(πx) — No Noise'),
    ('sin', 'sim_n', 'sin(πx) — σ=0.5'),
    ('x2',  'sim',   'x² — No Noise'),
    ('x2',  'sim_n', 'x² — σ=0.5'),
]

for ax, (tkey, skey, title) in zip(axes4, plot_configs):
    res = all_results[tkey][skey]
    x_pos = np.arange(3)
    b2  = [min(res[k]['bias2'],    5) for k in ['constant','linear','origin']]
    var = [min(res[k]['variance'], 5) for k in ['constant','linear','origin']]
    noi = [res[k]['noise']            for k in ['constant','linear','origin']]

    ax.bar(x_pos-0.25, b2,  0.22, label='Bias²',    color='#5E4BCC', alpha=0.85)
    ax.bar(x_pos,      var, 0.22, label='Variance', color='#1D9E75', alpha=0.85)
    ax.bar(x_pos+0.25, noi, 0.22, label='Noise',    color='#D85A30', alpha=0.85)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(['Const', 'Linear', 'Origin'], fontsize=10)
    ax.set_title(title, fontweight='500', fontsize=10)
    ax.set_ylabel('Value (capped at 5)')
    ax.legend(fontsize=8); ax.grid(True, axis='y')

    # annotate actual values if capped
    for i,(k) in enumerate(['constant','linear','origin']):
        v = res[k]['variance']
        if v > 5:
            ax.text(i, 5.05, f'↑{v:.0f}', ha='center', fontsize=7, color='#1D9E75')

fig4.tight_layout()
fig4.savefig('/mnt/user-data/outputs/fig_summary_bars.png', dpi=130, bbox_inches='tight')
plt.close(fig4)
print("Saved fig_summary_bars.png")

# ══════════════════════════════════════════════════════════════════
# PRINT TABLE
# ══════════════════════════════════════════════════════════════════

print("\n" + "═"*76)
print("  ANALYTICAL vs SIMULATION SUMMARY")
print("═"*76)
keys = ['constant', 'linear', 'origin']
for tkey, data in all_results.items():
    for ns_tag, an_key, sim_key in [('No Noise','an','sim'),('Noise σ=0.5','an_n','sim_n')]:
        print(f"\n▶ f(x)={data['lbl']}  [{ns_tag}]")
        print(f"  {'Model':<20}  {'Bias²(Ana)':>11} {'Bias²(Sim)':>11}  "
              f"{'Var(Ana)':>10} {'Var(Sim)':>10}")
        print(f"  {'-'*68}")
        an  = data[an_key]
        sim = data[sim_key]
        for k in keys:
            ab2  = f"{an[k]['bias2']:.4f}"
            sb2  = f"{sim[k]['bias2']:.4f}"
            avar = f"{an[k]['variance']:.4f}" if an[k]['variance'] is not None else "  N/A*"
            svar = f"{sim[k]['variance']:.4f}"
            print(f"  {MLABEL[k]:<20}  {ab2:>11} {sb2:>11}  {avar:>10} {svar:>10}")

print("\n* Variance for Linear/Origin requires E[b²] via simulation (not shown analytically)")
print("  Linear model with m=2 has extremely high variance when x₁≈x₂ (near-singular)")
print("═"*76)