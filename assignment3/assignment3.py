"""
Assignment 3: Model Selection & Overfitting Simulation
- Target Function: f(x) = sin(pi * x)
- Sampling: x ~ Uniform[-1, 1], y = f(x) + N(0, sigma^2)
- Model: Polynomial degree d = 0, 1, ..., D
- Fitting: Normal Equation via np.linalg.lstsq
- Evaluation: Resubstitution (Train MSE), K-Fold Cross-Validation (CV MSE), True E_out
- Experiments:
  1) Single Dataset Simulation
  2) Monte Carlo Simulation (Multiple Datasets)
  3) Sensitivity Analysis (Varying n and sigma)
  4) Coefficient Magnitude Tracking (|w|)
"""

import numpy as np
import matplotlib.pyplot as plt
import os

rng = np.random.default_rng(42)

# โฟลเดอร์สำหรับบันทึกกราฟ .png

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs_model_selection")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================

# 1) Setup Baseline Parameters & Target Function

# ============================================================

TARGET_FN = lambda x: np.sin(np.pi * x)
N_DEFAULT = 30           # ขนาดตัวอย่างเริ่มต้น

SIGMA_DEFAULT = 0.2      # Noise standard deviation เริ่มต้น

MAX_DEGREE = 10          # ดีกรีสูงสุด D = 10

K_FOLDS = 5              # K-Fold CV

N_TRIALS = 300           # จำนวนรอบทำซ้ำสำหรับ Monte Carlo

N_TEST = 1000            # ขนาด Test Set สำหรับประมาณค่า E_out จริง


X_LOW, X_HIGH = -1.0, 1.0
TEST_X = np.linspace(X_LOW, X_HIGH, N_TEST)
TEST_Y = TARGET_FN(TEST_X)  # True target without noise for true E_out calculation



# ============================================================

# 2) Helper Functions: Sampling, Polynomial Features, Fitting

# ============================================================

def sample_dataset(n=N_DEFAULT, sigma=SIGMA_DEFAULT):
    """สุ่ม x ~ Uniform[-1, 1] จำนวน n จุด และสร้าง y = sin(pi*x) + noise"""
    x = rng.uniform(X_LOW, X_HIGH, n)
    y = TARGET_FN(x)
    if sigma > 0:
        y += rng.normal(0.0, sigma, n)
    return x, y


def poly_design_matrix(x, degree):
    """สร้าง Design Matrix สำหรับ พหุนามดีกรี d: X = [1, x, x^2, ..., x^d]"""
    x = np.asarray(x, dtype=float).reshape(-1, 1)
    cols = [x ** i for i in range(degree + 1)]
    return np.hstack(cols)


def fit_poly(x, y, degree):
    """ฟิตพหุนามด้วย Normal Equation ผ่าน np.linalg.lstsq (no gradient descent)"""
    X = poly_design_matrix(x, degree)
    weights, *_ = np.linalg.lstsq(X, y, rcond=None)
    return weights


def predict_poly(weights, x):
    """ทำนายผลจากพารามิเตอร์ weights"""
    degree = len(weights) - 1
    X = poly_design_matrix(x, degree)
    return X @ weights


def compute_mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)


def kfold_cv(x, y, degree, k=K_FOLDS):
    """คำนวณ K-Fold Cross-Validation Error"""
    n = len(x)
    indices = np.arange(n)
    rng.shuffle(indices)  # สุ่มสลับดัชนีข้อมูล

    
    folds = np.array_split(indices, k)
    cv_errors = []
    
    for i in range(k):
        val_idx = folds[i]
        train_idx = np.hstack([folds[j] for j in range(k) if j != i])
        
        x_tr, y_tr = x[train_idx], y[train_idx]
        x_val, y_val = x[val_idx], y[val_idx]
        
        # ฟิตโมเดลด้วย train fold และทดสอบด้วย val fold

        w = fit_poly(x_tr, y_tr, degree)
        pred_val = predict_poly(w, x_val)
        cv_errors.append(compute_mse(y_val, pred_val))
        
    return np.mean(cv_errors)


# ============================================================

# 3) Step 1: Single Dataset Simulation & Fit Visualization

# ============================================================

def run_single_dataset_experiment(n=N_DEFAULT, sigma=SIGMA_DEFAULT):
    print(f"\n--- 1) Single Dataset Simulation (n={n}, sigma={sigma}) ---")
    x_train, y_train = sample_dataset(n, sigma)
    
    train_errors = []
    cv_errors = []
    out_errors = []
    max_weights = []
    
    degrees = list(range(MAX_DEGREE + 1))
    
    for d in degrees:
        # Fit บน Training set ทั้งหมด

        w = fit_poly(x_train, y_train, d)
        
        # 1) Resubstitution (Train) Error

        pred_train = predict_poly(w, x_train)
        err_in = compute_mse(y_train, pred_train)
        
        # 2) CV Error

        err_cv = kfold_cv(x_train, y_train, d, k=K_FOLDS)
        
        # 3) True Out-of-sample Error (เทียบกับ Test set ขนาดใหญ่)

        pred_test = predict_poly(w, TEST_X)
        err_out = compute_mse(TEST_Y, pred_test)
        
        # 4) Maximum weight magnitude |w|

        max_w = np.max(np.abs(w))
        
        train_errors.append(err_in)
        cv_errors.append(err_cv)
        out_errors.append(err_out)
        max_weights.append(max_w)
        
    best_d_cv = degrees[np.argmin(cv_errors)]
    best_d_out = degrees[np.argmin(out_errors)]
    print(f"  [Single Run] Best Degree selected by CV (E_cv)   : d = {best_d_cv}")
    print(f"  [Single Run] Best Degree selected by True E_out : d = {best_d_out}")
    
    # วาดกราฟข้อ 1: Error comparison vs Degree & Weight Magnitude

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    
    ax1.plot(degrees, train_errors, "o-", label="Train Error (Resubstitution)", color="tab:blue")
    ax1.plot(degrees, cv_errors, "s-", label=f"{K_FOLDS}-Fold CV Error", color="tab:orange")
    ax1.plot(degrees, out_errors, "^-", label="True E_out", color="tab:green")
    ax1.set_yscale("log")
    ax1.set_xlabel("Polynomial Degree (d)")
    ax1.set_ylabel("MSE (Log scale)")
    ax1.set_title(f"Errors vs Degree (Single Dataset, n={n}, sigma={sigma})")
    ax1.grid(alpha=0.3)
    ax1.legend()
    
    ax2.plot(degrees, max_weights, "o-", color="tab:red")
    ax2.set_yscale("log")
    ax2.set_xlabel("Polynomial Degree (d)")
    ax2.set_ylabel("Max Coefficient Magnitude |w| (Log scale)")
    ax2.set_title("Exploding Weights Analysis")
    ax2.grid(alpha=0.3)
    
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "1_single_dataset_errors_and_weights.png"), dpi=140)
    plt.close(fig)


# ============================================================

# 4) Step 2: Monte Carlo Simulation (Multiple Datasets)

# ============================================================

def run_monte_carlo_simulation(n=N_DEFAULT, sigma=SIGMA_DEFAULT, n_trials=N_TRIALS):
    print(f"\n--- 2) Monte Carlo Simulation ({n_trials} trials, n={n}, sigma={sigma}) ---")
    degrees = list(range(MAX_DEGREE + 1))
    
    mc_train = np.zeros((n_trials, MAX_DEGREE + 1))
    mc_cv    = np.zeros((n_trials, MAX_DEGREE + 1))
    mc_out   = np.zeros((n_trials, MAX_DEGREE + 1))
    
    selected_d_by_train = []
    selected_d_by_cv    = []
    selected_d_by_out   = []
    
    for t in range(n_trials):
        x_tr, y_tr = sample_dataset(n, sigma)
        
        for d in degrees:
            w = fit_poly(x_tr, y_tr, d)
            mc_train[t, d] = compute_mse(y_tr, predict_poly(w, x_tr))
            mc_cv[t, d]    = kfold_cv(x_tr, y_tr, d, k=K_FOLDS)
            mc_out[t, d]   = compute_mse(TEST_Y, predict_poly(w, TEST_X))
            
        selected_d_by_train.append(degrees[np.argmin(mc_train[t])])
        selected_d_by_cv.append(degrees[np.argmin(mc_cv[t])])
        selected_d_by_out.append(degrees[np.argmin(mc_out[t])])
        
    # ค่ากลาง (Mean) ของแต่ละ Error ในแต่ละดีกรี

    mean_train = mc_train.mean(axis=0)
    mean_cv    = mc_cv.mean(axis=0)
    mean_out   = mc_out.mean(axis=0)
    
    print("\nMean Errors Across Monte Carlo Trials:")
    print(f"{'Degree':<8} {'Mean Train MSE':<16} {'Mean CV MSE':<16} {'Mean True E_out':<16}")
    print("-" * 56)
    for d in degrees:
        print(f"{d:<8d} {mean_train[d]:<16.5f} {mean_cv[d]:<16.5f} {mean_out[d]:<16.5f}")
        
    print(f"\nAverage degree selected by Training Error : {np.mean(selected_d_by_train):.2f} (Most frequent: {np.bincount(selected_d_by_train).argmax()})")
    print(f"Average degree selected by CV Error       : {np.mean(selected_d_by_cv):.2f} (Most frequent: {np.bincount(selected_d_by_cv).argmax()})")
    print(f"Average degree selected by True E_out     : {np.mean(selected_d_by_out):.2f} (Most frequent: {np.bincount(selected_d_by_out).argmax()})")

    # พล็อตเปรียบเทียบค่าเฉลี่ย

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(degrees, mean_train, "o-", label="Mean E_in (Train)", color="tab:blue")
    ax.plot(degrees, mean_cv, "s-", label="Mean E_cv (CV)", color="tab:orange")
    ax.plot(degrees, mean_out, "^-", label="Mean True E_out", color="tab:green")
    ax.set_yscale("log")
    ax.set_xlabel("Polynomial Degree (d)")
    ax.set_ylabel("Mean MSE (Log scale)")
    ax.set_title(f"Monte Carlo Mean Errors over {n_trials} Trials (n={n}, sigma={sigma})")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "2_monte_carlo_mean_errors.png"), dpi=140)
    plt.close(fig)


# ============================================================

# 5) Step 3: Sensitivity Analysis (Varying n and sigma)

# ============================================================

def run_sensitivity_analysis():
    print("\n--- 3) Sensitivity Analysis (Varying n and sigma) ---")
    degrees = list(range(MAX_DEGREE + 1))
    
    # 3.1) แปรผันขนาดตัวอย่าง n (คงค่า sigma = 0.2)

    n_list = [10, 30, 100]
    sigma_fixed = 0.2
    
    fig, ax = plt.subplots(figsize=(8, 5))
    for n_val in n_list:
        cv_means = []
        for d in degrees:
            # ทำซ้ำ 100 รอบสั้นๆ เพื่อความนิ่งของเส้น

            cv_single = [kfold_cv(*sample_dataset(n_val, sigma_fixed), d) for _ in range(100)]
            cv_means.append(np.mean(cv_single))
        ax.plot(degrees, cv_means, "o-", label=f"n = {n_val}")
        
    ax.set_yscale("log")
    ax.set_xlabel("Polynomial Degree (d)")
    ax.set_ylabel("Mean CV Error (Log scale)")
    ax.set_title(f"Effect of Sample Size (n) on Overfitting (sigma={sigma_fixed})")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "3_sensitivity_varying_n.png"), dpi=140)
    plt.close(fig)

    # 3.2) แปรผันระดับ Noise sigma (คงค่า n = 30)

    sigma_list = [0.05, 0.2, 0.6]
    n_fixed = 30
    
    fig, ax = plt.subplots(figsize=(8, 5))
    for sig_val in sigma_list:
        cv_means = []
        for d in degrees:
            cv_single = [kfold_cv(*sample_dataset(n_fixed, sig_val), d) for _ in range(100)]
            cv_means.append(np.mean(cv_single))
        ax.plot(degrees, cv_means, "s-", label=f"sigma = {sig_val}")
        
    ax.set_yscale("log")
    ax.set_xlabel("Polynomial Degree (d)")
    ax.set_ylabel("Mean CV Error (Log scale)")
    ax.set_title(f"Effect of Noise Level (sigma) on Overfitting (n={n_fixed})")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "4_sensitivity_varying_sigma.png"), dpi=140)
    plt.close(fig)


# ============================================================

# Main Execution

# ============================================================

if __name__ == "__main__":
    print("=============================================================")
    print("   Assignment 3: Model Selection & Overfitting Simulation    ")
    print("=============================================================")
    
    # 1. ทดลองบนข้อมูลชุดเดียว

    run_single_dataset_experiment(n=N_DEFAULT, sigma=SIGMA_DEFAULT)
    
    # 2. Monte Carlo Simulation ทำซ้ำหลายชุดข้อมูล

    run_monte_carlo_simulation(n=N_DEFAULT, sigma=SIGMA_DEFAULT, n_trials=N_TRIALS)
    
    # 3. Sensitivity Analysis สังเกตการเปลี่ยน n และ sigma

    run_sensitivity_analysis()
    
    print(f"\n[Finished] บันทึกรูปภาพกราฟทั้งหมดลงในโฟลเดอร์: {OUTPUT_DIR}")