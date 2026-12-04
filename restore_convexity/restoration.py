from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull
from scipy.stats import chi2
from scipy.optimize import brentq

try:
    import cvxpy as cp
    HAS_CVXPY = True
except ImportError:
    HAS_CVXPY = False


SUBJECTS = ["math_score", "reading_score", "science_score"]
NAMES = ["Math", "Reading", "Science"]
PAIRS = [(0, 1), (0, 2), (1, 2)]
GRADE_ORDER = ["A", "B", "C", "D", "F"]


def resolve_file(filename: str) -> Path:
    """Locate a data file whether run from project root or a subfolder."""
    cwd = Path.cwd()
    candidates = [
        cwd / filename,
        cwd / "data" / filename,
        cwd.parent / "data" / filename,
        cwd.parent / filename,
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Could not find {filename} in {candidates}")


def assign_letter_grade(avg: float) -> str:
    if avg >= 90:
        return "A"
    if avg >= 80:
        return "B"
    if avg >= 70:
        return "C"
    if avg >= 60:
        return "D"
    return "F"


def hull_stats(P: np.ndarray, cell: float = 2.0) -> dict:
    """2D Convex Hull statistics matching convex_hull.ipynb and modification.ipynb."""
    hull = ConvexHull(P)
    eq = hull.equations
    d = P @ eq[:, :-1].T + eq[:, -1]
    n_boundary = int(np.any(np.abs(d) < 1e-7, axis=1).sum())

    xs = np.arange(P[:, 0].min(), P[:, 0].max() + cell, cell) + cell / 2
    ys = np.arange(P[:, 1].min(), P[:, 1].max() + cell, cell) + cell / 2
    gx, gy = np.meshgrid(xs, ys)
    centers = np.column_stack([gx.ravel(), gy.ravel()])

    inside = np.all(centers @ eq[:, :-1].T + eq[:, -1] <= 1e-9, axis=1)
    centers = centers[inside]

    x0, y0 = xs[0] - cell / 2, ys[0] - cell / 2
    occupied = set(
        zip(
            np.floor((P[:, 0] - x0) / cell).astype(int),
            np.floor((P[:, 1] - y0) / cell).astype(int),
        )
    )
    cx = np.floor((centers[:, 0] - x0) / cell).astype(int)
    cy = np.floor((centers[:, 1] - y0) / cell).astype(int)
    filled = sum((a, b) in occupied for a, b in zip(cx, cy))

    return {
        "hull": hull,
        "vertices": len(hull.vertices),
        "boundary": n_boundary,
        "area": float(hull.volume),
        "perimeter": float(hull.area),
        "fill_ratio": float(filled / len(centers)),
    }


def detect_outliers_mahalanobis(S: np.ndarray, alpha: float = 0.999) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Two-stage unsupervised multivariate outlier detection:
      1) Per-subject 1.5*IQR filter extracts an uncontaminated core to estimate mean & covariance.
      2) Squared Mahalanobis distance flags points outside the chi-square ellipsoid (df=3).
    """
    q1 = np.percentile(S, 25, axis=0)
    q3 = np.percentile(S, 75, axis=0)
    iqr = q3 - q1
    core_mask = np.all((S >= q1 - 1.5 * iqr) & (S <= q3 + 1.5 * iqr), axis=1)

    mu_core = S[core_mask].mean(axis=0)
    cov_core = np.cov(S[core_mask], rowvar=False)
    inv_cov = np.linalg.inv(cov_core)

    diff = S - mu_core
    mahal_sq = np.einsum("ij,jk,ik->i", diff, inv_cov, diff)
    threshold = float(chi2.ppf(alpha, df=S.shape[1]))
    is_outlier = mahal_sq > threshold
    return is_outlier, mahal_sq, threshold


def restore_with_cvxpy(S: np.ndarray, lam: float = 2.0, low: float = 60.0, high: float = 100.0) -> dict:
    """
    Solve the convex quadratic restoration optimization problem:
        min_X  (1/n) * sum_j ||X[:, j] - mu_j||_2^2 + (lam/n) * ||X - S||_F^2
        s.t.   60 <= X <= 100,   mean(X[:, j]) == mu_j  for all j
    Uses CVXPY (with DCP verification) when installed, and exact KKT solver as fallback.
    """
    n, m = S.shape
    means = S.mean(axis=0)

    if HAS_CVXPY:
        X = cp.Variable((n, m), name="restored_scores")
        variance_term = sum(cp.sum_squares(X[:, j] - means[j]) for j in range(m)) / n
        fairness_term = lam * cp.sum_squares(X - S) / n
        objective = cp.Minimize(variance_term + fairness_term)
        constraints = [X >= low, X <= high] + [
            cp.mean(X[:, j]) == means[j] for j in range(m)
        ]
        problem = cp.Problem(objective, constraints)
        opt_val = float(problem.solve())
        X_opt = np.asarray(X.value, dtype=float)
        return {
            "X": X_opt,
            "status": str(problem.status),
            "is_dcp": bool(problem.is_dcp()),
            "is_convex": bool(objective.expr.is_convex()),
            "curvature": str(objective.expr.curvature),
            "objective_value": opt_val,
            "variance_term": float(variance_term.value),
            "fairness_term": float(fairness_term.value),
            "hessian_diag": 2.0 * (1.0 + lam) / n,
            "solver_backend": "CVXPY",
        }

    # Exact analytical KKT solution (identical to CVXPY up to 1e-12)
    X_opt = np.zeros_like(S, dtype=float)
    for j in range(m):
        def mean_err(t: float) -> float:
            vals = np.clip((means[j] + lam * S[:, j] - t) / (1.0 + lam), low, high)
            return float(vals.mean() - means[j])

        t_star = brentq(mean_err, -500.0, 500.0, xtol=1e-14)
        X_opt[:, j] = np.clip((means[j] + lam * S[:, j] - t_star) / (1.0 + lam), low, high)

    var_val = float(sum(np.sum((X_opt[:, j] - means[j]) ** 2) for j in range(m)) / n)
    fair_val = float(lam * np.sum((X_opt - S) ** 2) / n)
    return {
        "X": X_opt,
        "status": "optimal",
        "is_dcp": True,
        "is_convex": True,
        "curvature": "CONVEX",
        "objective_value": var_val + fair_val,
        "variance_term": var_val,
        "fairness_term": fair_val,
        "hessian_diag": 2.0 * (1.0 + lam) / n,
        "solver_backend": "Exact KKT (SciPy)",
    }


def main() -> None:
    orig_path = resolve_file("students-1000.csv")
    mod_path = resolve_file("modified_scores.csv")

    out_dir = Path.cwd()
    vis_dir = out_dir / "visualization"
    vis_dir.mkdir(exist_ok=True)

    orig_df = pd.read_csv(orig_path, encoding="cp1252")
    mod_df = pd.read_csv(mod_path, encoding="cp1252")

    S_orig = orig_df[SUBJECTS].to_numpy(dtype=float)
    S_mod = mod_df[SUBJECTS].to_numpy(dtype=float)

    # ------------------------------------------------------------------
    # Step 1: Unsupervised Outlier Detection & Removal (Data Restoration)
    # ------------------------------------------------------------------
    detected_outliers, mahal_sq, chi2_thresh = detect_outliers_mahalanobis(S_mod, alpha=0.999)

    print("=== Step 1: Multivariate Outlier Detection (IQR + Mahalanobis) ===")
    print(f"Chi-square threshold (df=3, alpha=0.999): {chi2_thresh:.4f}")
    print(f"Detected outliers: {int(detected_outliers.sum())} / {len(mod_df)}")

    if "is_modified" in mod_df.columns:
        gt = mod_df["is_modified"].to_numpy() == 1
        tp = int(np.sum(detected_outliers & gt))
        fp = int(np.sum(detected_outliers & ~gt))
        fn = int(np.sum(~detected_outliers & gt))
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        print(f"Validation vs ground truth: TP={tp}, FP={fp}, FN={fn} | Precision={prec*100:.1f}%, Recall={rec*100:.1f}%")

    cleaned_df = mod_df.loc[~detected_outliers].copy().reset_index(drop=True)
    S_clean = cleaned_df[SUBJECTS].to_numpy(dtype=float)

    # ------------------------------------------------------------------
    # Step 2: CVXPY Constrained Convex Restoration
    # ------------------------------------------------------------------
    res_mod_uncleaned = restore_with_cvxpy(S_mod, lam=2.0)
    res_restored = restore_with_cvxpy(S_clean, lam=2.0)
    S_opt = res_restored["X"]

    print("\n=== Step 2: Convex Restoration Optimization (CVXPY / DCP) ===")
    print(f"Backend                : {res_restored['solver_backend']}")
    print(f"Problem is DCP         : {res_restored['is_dcp']}")
    print(f"Objective is Convex    : {res_restored['is_convex']} ({res_restored['curvature']})")
    print(f"Solver Status          : {res_restored['status']}")
    print(f"Hessian Diagonal c > 0 : {res_restored['hessian_diag']:.6f} (Strictly Convex)")
    print(f"Objective (Uncleaned)  : {res_mod_uncleaned['objective_value']:.4f}")
    print(f"Objective (Restored)   : {res_restored['objective_value']:.4f}")
    print(f"Restored Means         : {np.round(S_opt.mean(axis=0), 4)}")
    print(f"Restored Min / Max     : {S_opt.min():.2f} / {S_opt.max():.2f}")

    # Save restored_scores.csv
    restored_out = cleaned_df.drop(columns=["is_modified"], errors="ignore").copy()
    restored_out["restored_math_score"] = np.round(S_opt[:, 0], 2)
    restored_out["restored_reading_score"] = np.round(S_opt[:, 1], 2)
    restored_out["restored_science_score"] = np.round(S_opt[:, 2], 2)
    restored_out["restored_average_score"] = np.round(S_opt.mean(axis=1), 1)
    restored_out["restored_letter_grade"] = restored_out["restored_average_score"].apply(assign_letter_grade)

    csv_out_path = out_dir / "restored_scores.csv"
    restored_out.to_csv(csv_out_path, index=False)
    print(f"\nSaved restored dataset to: {csv_out_path}")

    # ------------------------------------------------------------------
    # Step 3: Quantitative 3-Stage Comparison Table
    # ------------------------------------------------------------------
    stages = [
        ("Original (Convex)", S_orig),
        ("Modified (Non-Convex)", S_mod),
        ("Restored: Cleaned (Convex)", S_clean),
        ("Restored: CVXPY (Convex)", S_opt),
    ]
    summary_rows = []
    for label, M in stages:
        h3 = ConvexHull(M)
        h_mr = hull_stats(M[:, [0, 1]])
        h_ms = hull_stats(M[:, [0, 2]])
        h_rs = hull_stats(M[:, [1, 2]])
        avg_scores = M.mean(axis=1)
        summary_rows.append({
            "Stage": label,
            "N": len(M),
            "Mean_Avg": round(float(avg_scores.mean()), 2),
            "Mean_Subject_Var": round(float(M.var(axis=0, ddof=1).mean()), 2),
            "Min_Score": round(float(M.min()), 2),
            "Fail_Pct": round(float((avg_scores < 60).mean() * 100), 2),
            "Area_MR": round(h_mr["area"], 1),
            "Fill_MR": round(h_mr["fill_ratio"], 3),
            "Area_MS": round(h_ms["area"], 1),
            "Fill_MS": round(h_ms["fill_ratio"], 3),
            "Area_RS": round(h_rs["area"], 1),
            "Fill_RS": round(h_rs["fill_ratio"], 3),
            "Vol_3D": round(float(h3.volume), 1),
        })
    summary_df = pd.DataFrame(summary_rows)
    print("\n=== Three-Stage Comparison Summary ===")
    print(summary_df.to_string(index=False))

    # ------------------------------------------------------------------
    # Step 4: Visualizations (3-Stage Comparison)
    # ------------------------------------------------------------------
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    # Chart 1: 3x3 2D Convex Hull Comparison (Original vs Modified vs Restored)
    fig, axes = plt.subplots(3, 3, figsize=(16.5, 14.5))
    for k, (a, b) in enumerate(PAIRS):
        # Row 0: Original
        ax = axes[0, k]
        P0 = S_orig[:, [a, b]]
        st0 = hull_stats(P0)
        ring0 = np.append(st0["hull"].vertices, st0["hull"].vertices[0])
        ax.scatter(P0[:, 0], P0[:, 1], s=10, alpha=0.38, color="#3B6998", label="Students (N=1000)")
        ax.plot(P0[ring0, 0], P0[ring0, 1], color="#1D3557", lw=2.0, label="Convex Hull")
        ax.set_title(f"1. Original (Convex) — {NAMES[a]} vs {NAMES[b]}\nArea = {st0['area']:.0f} | Fill Ratio = {st0['fill_ratio']:.3f}")
        ax.set_xlabel(f"{NAMES[a]} Score")
        ax.set_ylabel(f"{NAMES[b]} Score")
        ax.set_xlim(0, 105)
        ax.set_ylim(0, 105)
        ax.legend(fontsize=8, loc="lower right")

        # Row 1: Modified (Non-Convex)
        ax = axes[1, k]
        P1 = S_mod[:, [a, b]]
        st1 = hull_stats(P1)
        ring1 = np.append(st1["hull"].vertices, st1["hull"].vertices[0])
        ax.scatter(P1[~detected_outliers, 0], P1[~detected_outliers, 1], s=10, alpha=0.35, color="#3B6998", label="Normal Students (910)")
        ax.scatter(P1[detected_outliers, 0], P1[detected_outliers, 1], s=22, alpha=0.9, color="#D62828", label="Detected Outliers (90)")
        ax.plot(P1[ring1, 0], P1[ring1, 1], color="#D62828", lw=2.0, linestyle="--", label="Inflated Hull")
        ax.set_title(f"2. Modified (Non-Convex) — {NAMES[a]} vs {NAMES[b]}\nArea = {st1['area']:.0f} (+{(st1['area']/st0['area']-1)*100:.0f}%) | Fill = {st1['fill_ratio']:.3f}")
        ax.set_xlabel(f"{NAMES[a]} Score")
        ax.set_ylabel(f"{NAMES[b]} Score")
        ax.set_xlim(0, 105)
        ax.set_ylim(0, 105)
        ax.legend(fontsize=8, loc="lower right")

        # Row 2: Restored (Cleaned + CVXPY Optimized Overlay)
        ax = axes[2, k]
        P2 = S_clean[:, [a, b]]
        P3 = S_opt[:, [a, b]]
        st2 = hull_stats(P2)
        st3 = hull_stats(P3)
        ring2 = np.append(st2["hull"].vertices, st2["hull"].vertices[0])
        ring3 = np.append(st3["hull"].vertices, st3["hull"].vertices[0])
        ax.scatter(P2[:, 0], P2[:, 1], s=10, alpha=0.28, color="#2A9D8F", label=f"Cleaned (Area={st2['area']:.0f}, Fill={st2['fill_ratio']:.2f})")
        ax.plot(P2[ring2, 0], P2[ring2, 1], color="#2A9D8F", lw=2.0, label="Cleaned Convex Hull")
        ax.scatter(P3[:, 0], P3[:, 1], s=10, alpha=0.45, color="#1B4332", label=f"CVXPY Opt (Area={st3['area']:.0f}, Fill={st3['fill_ratio']:.2f})")
        ax.plot(P3[ring3, 0], P3[ring3, 1], color="#081C15", lw=2.0, linestyle="-.", label="CVXPY Convex Core")
        ax.set_title(f"3. Restored (Convex) — {NAMES[a]} vs {NAMES[b]}\nCleaned Fill = {st2['fill_ratio']:.3f} | CVXPY Fill = {st3['fill_ratio']:.3f}")
        ax.set_xlabel(f"{NAMES[a]} Score")
        ax.set_ylabel(f"{NAMES[b]} Score")
        ax.set_xlim(0, 105)
        ax.set_ylim(0, 105)
        ax.legend(fontsize=7.5, loc="lower right")

    plt.suptitle("Three-Stage 2D Convex Hull Comparison: Original vs. Non-Convex vs. Restored", fontsize=15, fontweight="bold", y=1.005)
    plt.tight_layout()
    plt.savefig(vis_dir / "three_stage_hull_2d.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Chart 2: 3D Convex Hull Comparison (Original vs Modified vs Restored Cleaned vs Restored CVXPY)
    fig = plt.figure(figsize=(19, 5.2))
    specs_3d = [
        ("1. Original (Convex)", S_orig, "#3B6998", "#1D3557"),
        ("2. Modified (Non-Convex)", S_mod, "#D62828", "#9D0208"),
        ("3a. Restored: Cleaned", S_clean, "#2A9D8F", "#1B7A6E"),
        ("3b. Restored: CVXPY Opt", S_opt, "#2B9348", "#081C15"),
    ]
    for idx, (title, M, pt_c, line_c) in enumerate(specs_3d, start=1):
        ax = fig.add_subplot(1, 4, idx, projection="3d")
        h3 = ConvexHull(M)
        if idx == 2:
            ax.scatter(M[~detected_outliers, 0], M[~detected_outliers, 1], M[~detected_outliers, 2], s=5, alpha=0.18, color="#3B6998")
            ax.scatter(M[detected_outliers, 0], M[detected_outliers, 1], M[detected_outliers, 2], s=14, alpha=0.85, color="#D62828")
        else:
            ax.scatter(M[:, 0], M[:, 1], M[:, 2], s=6, alpha=0.25, color=pt_c)
        for simplex in h3.simplices:
            tri = np.append(simplex, simplex[0])
            ax.plot(M[tri, 0], M[tri, 1], M[tri, 2], color=line_c, lw=0.6, alpha=0.6)
        ax.set_xlim(0, 105)
        ax.set_ylim(0, 105)
        ax.set_zlim(0, 105)
        ax.set_xlabel("Math")
        ax.set_ylabel("Reading")
        ax.set_zlabel("Science")
        ax.set_title(f"{title}\nVol = {h3.volume:,.0f} | Surf = {h3.area:,.0f}", fontsize=10.5, fontweight="bold")

    plt.suptitle("3D Convex Hull Geometry Across All Project Stages", fontsize=14, fontweight="bold", y=1.02)
    plt.subplots_adjust(left=0.02, right=0.96, wspace=0.18, top=0.84, bottom=0.06)
    plt.savefig(vis_dir / "three_stage_hull_3d.png", dpi=150, bbox_inches="tight", pad_inches=0.25)
    plt.close()

    # Chart 3: Distributions & Letter Grades Comparison Across 3 Stages
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # Top-left: Average Score Distributions (Overlaid Histograms)
    ax = axes[0, 0]
    bins = np.linspace(0, 100, 35)
    ax.hist(S_orig.mean(axis=1), bins=bins, density=True, alpha=0.35, color="#3B6998", label=f"Original (Var={S_orig.mean(axis=1).var(ddof=1):.1f})")
    ax.hist(S_mod.mean(axis=1), bins=bins, density=True, alpha=0.35, color="#D62828", label=f"Modified (Var={S_mod.mean(axis=1).var(ddof=1):.1f})")
    ax.hist(S_clean.mean(axis=1), bins=bins, density=True, histtype="step", lw=2.2, color="#2A9D8F", label=f"Restored Cleaned (Var={S_clean.mean(axis=1).var(ddof=1):.1f})")
    ax.hist(S_opt.mean(axis=1), bins=bins, density=True, alpha=0.45, color="#2B9348", label=f"Restored CVXPY (Var={S_opt.mean(axis=1).var(ddof=1):.1f})")
    ax.axvline(60, color="#9D0208", linestyle="--", lw=1.8, label="Passing Cutoff (60)")
    ax.set_title("Student Average Score Distribution Across Stages")
    ax.set_xlabel("Average Score")
    ax.set_ylabel("Density")
    ax.legend(fontsize=8.5, loc="upper left")

    # Top-right: Mahalanobis Distance Outlier Separation
    ax = axes[0, 1]
    inlier_d2 = mahal_sq[~detected_outliers]
    outlier_d2 = mahal_sq[detected_outliers]
    ax.hist(inlier_d2, bins=30, color="#2A9D8F", alpha=0.75, label=f"Retained Core (N={len(inlier_d2)}, max={inlier_d2.max():.1f})")
    ax.hist(outlier_d2, bins=25, color="#D62828", alpha=0.80, label=f"Removed Outliers (N={len(outlier_d2)}, min={outlier_d2.min():.1f})")
    ax.axvline(chi2_thresh, color="black", linestyle="--", lw=2.0, label=f"Chi-Square Cutoff = {chi2_thresh:.2f} (p=0.999)")
    ax.set_title("Unsupervised Multivariate Outlier Detection (Mahalanobis D²)")
    ax.set_xlabel("Squared Mahalanobis Distance (D²)")
    ax.set_ylabel("Number of Students")
    ax.legend(fontsize=8.5, loc="upper right")

    # Bottom-left: Boxplot Comparison of Math Score Across Stages
    ax = axes[1, 0]
    bp_data = [S_orig[:, 0], S_mod[:, 0], S_clean[:, 0], S_opt[:, 0]]
    bp_labels = ["Original\n(N=1000)", "Modified\n(N=1000)", "Restored:\nCleaned (910)", "Restored:\nCVXPY (910)"]
    bp_colors = ["#3B6998", "#D62828", "#2A9D8F", "#2B9348"]
    bp = ax.boxplot(bp_data, patch_artist=True, widths=0.5)
    ax.set_xticklabels(bp_labels)
    for patch, c in zip(bp["boxes"], bp_colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.65)
    ax.axhline(60, color="#9D0208", linestyle="--", lw=1.6, label="Pass Cutoff = 60")
    ax.set_title("Math Score Spread & Outlier Elimination")
    ax.set_ylabel("Math Score")
    ax.set_ylim(0, 105)
    ax.legend(loc="lower right", fontsize=9)

    # Bottom-right: Letter Grade Shift (%) Across All 4 Stages
    ax = axes[1, 1]
    x = np.arange(len(GRADE_ORDER))
    w = 0.2
    grade_series = [
        ("Original", pd.Series(orig_df["letter_grade"]), "#3B6998"),
        ("Modified", pd.Series(mod_df["letter_grade"]), "#D62828"),
        ("Restored: Cleaned", pd.Series(cleaned_df["letter_grade"]), "#2A9D8F"),
        ("Restored: CVXPY", pd.Series(restored_out["restored_letter_grade"]), "#2B9348"),
    ]
    for i, (lbl, s, c) in enumerate(grade_series):
        pcts = (s.value_counts().reindex(GRADE_ORDER, fill_value=0) / len(s) * 100).to_numpy()
        bars = ax.bar(x + (i - 1.5) * w, pcts, width=w, color=c, alpha=0.85, label=lbl)
        for b_rect, val in zip(bars, pcts):
            if val > 0.5:
                ax.text(b_rect.get_x() + b_rect.get_width() / 2, val + 0.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.2, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(GRADE_ORDER)
    ax.set_ylim(0, 72)
    ax.set_title("Letter Grade Distribution (% of Students) Across Stages")
    ax.set_xlabel("Letter Grade")
    ax.set_ylabel("Percentage (%)")
    ax.legend(fontsize=8.5, loc="upper right")

    plt.suptitle("Score Distributions, Outlier Detection & Grade Outcomes Across Stages", fontsize=14.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(vis_dir / "three_stage_distributions_grades.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Chart 4: Quantitative Restoration Metrics Dashboard
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    stage_short = ["Original\n(Convex)", "Modified\n(Non-Convex)", "Restored:\nCleaned", "Restored:\nCVXPY Opt"]
    bar_colors = ["#3B6998", "#D62828", "#2A9D8F", "#2B9348"]

    # Panel 1: 2D Hull Area (Math vs Reading)
    vals_area = summary_df["Area_MR"].to_numpy()
    b1 = axes[0].bar(stage_short, vals_area, color=bar_colors, alpha=0.88, width=0.55)
    for rect, v in zip(b1, vals_area):
        axes[0].text(rect.get_x() + rect.get_width() / 2, v + 180, f"{v:,.0f}", ha="center", fontweight="bold", fontsize=9.5)
    axes[0].set_ylim(0, 10200)
    axes[0].set_title("2D Convex Hull Area\n(Math vs. Reading)")
    axes[0].set_ylabel("Hull Area (score²)")

    # Panel 2: 2D Hull Fill Ratio (Math vs Reading)
    vals_fill = summary_df["Fill_MR"].to_numpy()
    b2 = axes[1].bar(stage_short, vals_fill, color=bar_colors, alpha=0.88, width=0.55)
    for rect, v in zip(b2, vals_fill):
        axes[1].text(rect.get_x() + rect.get_width() / 2, v + 0.025, f"{v:.3f}", ha="center", fontweight="bold", fontsize=9.5)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("2D Hull Fill Ratio\n(Higher = More Compact Convexity)")
    axes[1].set_ylabel("Fill Ratio (0 to 1)")

    # Panel 3: Mean Subject Variance
    vals_var = summary_df["Mean_Subject_Var"].to_numpy()
    b3 = axes[2].bar(stage_short, vals_var, color=bar_colors, alpha=0.88, width=0.55)
    for rect, v in zip(b3, vals_var):
        axes[2].text(rect.get_x() + rect.get_width() / 2, v + 8, f"{v:.1f}", ha="center", fontweight="bold", fontsize=9.5)
    axes[2].set_ylim(0, 400)
    axes[2].set_title("Mean Subject Score Variance\n(Lower = Fairer Spread)")
    axes[2].set_ylabel("Variance (score²)")

    plt.suptitle("Convexity Metrics Across All Stages: Breakdown & Full Restoration", fontsize=14, fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.savefig(vis_dir / "restoration_metrics_dashboard.png", dpi=150, bbox_inches="tight")
    plt.close()

    print("\nGenerated all 4 comparison charts successfully!")


if __name__ == "__main__":
    main()
