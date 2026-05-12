"""
Box-Behnken Design of Experiments — Streamlit Web App
Phase 1: Define variables → Generate Excel design matrix
Phase 2: Upload filled results → Fit RSM → Visualise
"""

import io
import itertools
import warnings
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib import cm
from matplotlib.colors import Normalize
from scipy.stats import f as f_dist

from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

from openpyxl import Workbook
from openpyxl.styles import (
    Font, PatternFill, Alignment, Border, Side, numbers
)
from openpyxl.utils import get_column_letter

warnings.filterwarnings("ignore")

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Box-Behnken DoE",
    page_icon="🧪",
    layout="wide",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;700&family=Fraunces:ital,wght@0,300;0,600;0,800;1,300&display=swap');

html, body, [class*="css"] { font-family: 'Fraunces', serif; }
.stApp { background: #faf9f7; }

.title-block {
    background: #1c1917;
    border-radius: 12px;
    padding: 2rem 2.5rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.title-block::after {
    content: 'DoE';
    position: absolute; right: 2rem; top: 50%;
    transform: translateY(-50%);
    font-size: 5rem; font-weight: 800;
    color: rgba(255,255,255,0.04);
    font-family: 'IBM Plex Mono', monospace;
    pointer-events: none;
}
.title-block h1 {
    color: #fafaf9; font-size: 2rem; font-weight: 800;
    margin: 0 0 0.3rem 0; letter-spacing: -1px;
}
.title-block p { color: #a8a29e; margin: 0; font-size: 0.9rem; }

.step-pill {
    display: inline-flex; align-items: center; gap: 0.5rem;
    background: #fff; border: 1.5px solid #e7e5e4;
    border-radius: 100px; padding: 0.35rem 1rem;
    font-size: 0.8rem; font-weight: 600; color: #57534e;
    font-family: 'IBM Plex Mono', monospace;
    margin-bottom: 0.8rem;
}
.step-pill .dot {
    width: 8px; height: 8px; border-radius: 50%;
    background: #d97706; flex-shrink: 0;
}
.step-pill.active { border-color: #d97706; color: #92400e; }

.info-card {
    background: #fff; border: 1px solid #e7e5e4;
    border-radius: 10px; padding: 1.1rem 1.4rem;
    margin: 0.8rem 0;
}
.info-card .label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.68rem; font-weight: 700;
    text-transform: uppercase; letter-spacing: 2px;
    color: #a8a29e; margin-bottom: 0.3rem;
}
.info-card .value {
    font-size: 1.3rem; font-weight: 600; color: #1c1917;
    font-family: 'IBM Plex Mono', monospace;
}

.metric-grid { display: flex; gap: 0.7rem; flex-wrap: wrap; margin: 1rem 0; }
.metric-tile {
    flex: 1; min-width: 110px;
    background: #fff; border: 1px solid #e7e5e4;
    border-radius: 8px; padding: 0.9rem 1.1rem; text-align: center;
}
.metric-tile .mt-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.65rem; font-weight: 700;
    text-transform: uppercase; letter-spacing: 1.5px;
    color: #a8a29e; margin-bottom: 0.3rem;
}
.metric-tile .mt-value {
    font-size: 1.25rem; font-weight: 700;
    font-family: 'IBM Plex Mono', monospace; color: #1c1917;
}
.metric-tile .mt-value.amber { color: #d97706; }
.metric-tile .mt-value.green { color: #16a34a; }
.metric-tile .mt-value.red   { color: #dc2626; }
.metric-tile .mt-value.blue  { color: #2563eb; }

.section-title {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.7rem; font-weight: 700;
    text-transform: uppercase; letter-spacing: 2.5px;
    color: #a8a29e; border-bottom: 1px solid #e7e5e4;
    padding-bottom: 0.5rem; margin: 1.5rem 0 1rem 0;
}

.anova-table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
.anova-table th {
    background: #1c1917; color: #fafaf9;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.68rem; font-weight: 700;
    text-transform: uppercase; letter-spacing: 1px;
    padding: 0.6rem 0.9rem; text-align: left;
}
.anova-table td {
    padding: 0.55rem 0.9rem; border-bottom: 1px solid #f5f4f2;
    font-family: 'IBM Plex Mono', monospace; color: #292524;
}
.anova-table tr:hover td { background: #faf9f7; }
.sig { color: #16a34a; font-weight: 700; }
.not-sig { color: #a8a29e; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# Box-Behnken design generation
# ══════════════════════════════════════════════════════════════════════════════

def box_behnken_design(k: int, center_points: int = 3) -> np.ndarray:
    """
    Generate a Box-Behnken design matrix for k factors (3-7).
    Returns coded values in {-1, 0, +1}.
    """
    if k < 3:
        raise ValueError("Box-Behnken requires at least 3 factors.")

    # Generate all pairs of factors
    pairs = list(itertools.combinations(range(k), 2))
    two_level = np.array([[-1, 1], [1, -1], [-1, -1], [1, 1]])   # 2² factorial for each pair

    rows = []
    for i, j in pairs:
        for combo in two_level:
            row = np.zeros(k)
            row[i] = combo[0]
            row[j] = combo[1]
            rows.append(row)

    # Add center points
    for _ in range(center_points):
        rows.append(np.zeros(k))

    return np.array(rows)


def coded_to_natural(coded_val, low, high):
    """Convert coded value (-1, 0, +1) to natural units."""
    center = (high + low) / 2.0
    delta  = (high - low) / 2.0
    return center + coded_val * delta


# ══════════════════════════════════════════════════════════════════════════════
# Excel generation
# ══════════════════════════════════════════════════════════════════════════════

def build_excel(design_natural: pd.DataFrame, var_names, low_vals, high_vals,
                center_pts, target_name: str) -> bytes:
    wb = Workbook()

    # ── Sheet 1: Experimental Plan ──
    ws = wb.active
    ws.title = "Experimental Plan"

    dark    = "1C1917"
    amber   = "D97706"
    light   = "FAF9F7"
    white   = "FFFFFF"
    mid_bg  = "F5F4F2"

    header_font  = Font(name="Arial", bold=True, color=white, size=10)
    header_fill  = PatternFill("solid", start_color=dark)
    subhdr_font  = Font(name="Arial", bold=True, color=dark, size=9)
    subhdr_fill  = PatternFill("solid", start_color="E7E5E4")
    data_font    = Font(name="Arial", size=9, color=dark)
    center_align = Alignment(horizontal="center", vertical="center")
    thin_border  = Border(
        left=Side(style="thin", color="E7E5E4"),
        right=Side(style="thin", color="E7E5E4"),
        top=Side(style="thin", color="E7E5E4"),
        bottom=Side(style="thin", color="E7E5E4"),
    )

    # Title row
    ws.merge_cells("A1:{}1".format(get_column_letter(len(var_names) + 3)))
    title_cell = ws["A1"]
    title_cell.value = "Box-Behnken Design of Experiments"
    title_cell.font  = Font(name="Arial", bold=True, size=14, color=white)
    title_cell.fill  = PatternFill("solid", start_color=dark)
    title_cell.alignment = center_align
    ws.row_dimensions[1].height = 28

    # Sub-header info row
    ws.merge_cells("A2:{}2".format(get_column_letter(len(var_names) + 3)))
    info_cell = ws["A2"]
    info_cell.value = (
        f"Factors: {len(var_names)}  |  "
        f"Center points: {center_pts}  |  "
        f"Total runs: {len(design_natural)}  |  "
        f"Target: {target_name}"
    )
    info_cell.font  = Font(name="Arial", size=9, italic=True, color="78716C")
    info_cell.fill  = PatternFill("solid", start_color=mid_bg)
    info_cell.alignment = center_align
    ws.row_dimensions[2].height = 18

    # Variable info rows
    ws["A3"] = "Variable"
    ws["A3"].font = subhdr_font
    ws["A3"].fill = subhdr_fill
    ws["A3"].alignment = center_align

    for idx, (vn, lo, hi) in enumerate(zip(var_names, low_vals, high_vals)):
        col = get_column_letter(idx + 2)
        cell = ws[f"{col}3"]
        cell.value = vn
        cell.font  = Font(name="Arial", bold=True, size=9, color=dark)
        cell.fill  = subhdr_fill
        cell.alignment = center_align

    ws["A4"] = "Low (−1)"
    ws["A5"] = "Center (0)"
    ws["A6"] = "High (+1)"
    for r, lbl in zip([4, 5, 6], ["Low (−1)", "Center (0)", "High (+1)"]):
        ws[f"A{r}"].value = lbl
        ws[f"A{r}"].font  = Font(name="Arial", size=9, italic=True, color="78716C")
        ws[f"A{r}"].alignment = center_align

    for idx, (lo, hi) in enumerate(zip(low_vals, high_vals)):
        col = get_column_letter(idx + 2)
        center_val = (lo + hi) / 2
        ws[f"{col}4"].value = lo
        ws[f"{col}5"].value = center_val
        ws[f"{col}6"].value = hi
        for r in [4, 5, 6]:
            ws[f"{col}{r}"].font = data_font
            ws[f"{col}{r}"].alignment = center_align
            ws[f"{col}{r}"].number_format = "0.###"

    ws.row_dimensions[3].height = 16
    ws.row_dimensions[4].height = 14
    ws.row_dimensions[5].height = 14
    ws.row_dimensions[6].height = 14

    # Blank spacer
    ws.row_dimensions[7].height = 10

    # Column headers for design matrix
    header_row = 8
    ws[f"A{header_row}"] = "Run"
    ws[f"A{header_row}"].font  = header_font
    ws[f"A{header_row}"].fill  = PatternFill("solid", start_color=amber)
    ws[f"A{header_row}"].alignment = center_align

    for idx, vn in enumerate(var_names):
        col = get_column_letter(idx + 2)
        ws[f"{col}{header_row}"] = vn
        ws[f"{col}{header_row}"].font  = header_font
        ws[f"{col}{header_row}"].fill  = PatternFill("solid", start_color=dark)
        ws[f"{col}{header_row}"].alignment = center_align

    # Target column header
    target_col = get_column_letter(len(var_names) + 2)
    ws[f"{target_col}{header_row}"] = target_name
    ws[f"{target_col}{header_row}"].font  = Font(name="Arial", bold=True, color=dark, size=10)
    ws[f"{target_col}{header_row}"].fill  = PatternFill("solid", start_color="FEF3C7")
    ws[f"{target_col}{header_row}"].alignment = center_align
    ws[f"{target_col}{header_row}"].border = Border(
        left=Side(style="medium", color=amber),
        right=Side(style="medium", color=amber),
        top=Side(style="medium", color=amber),
        bottom=Side(style="medium", color=amber),
    )

    notes_col = get_column_letter(len(var_names) + 3)
    ws[f"{notes_col}{header_row}"] = "Notes"
    ws[f"{notes_col}{header_row}"].font  = header_font
    ws[f"{notes_col}{header_row}"].fill  = PatternFill("solid", start_color=dark)
    ws[f"{notes_col}{header_row}"].alignment = center_align

    ws.row_dimensions[header_row].height = 20

    # Data rows
    for run_idx, row_data in design_natural.iterrows():
        excel_row = header_row + run_idx + 1
        fill_bg = PatternFill("solid", start_color=white if run_idx % 2 == 0 else mid_bg)

        ws[f"A{excel_row}"] = run_idx + 1
        ws[f"A{excel_row}"].font  = Font(name="Arial", bold=True, size=9, color="78716C")
        ws[f"A{excel_row}"].fill  = fill_bg
        ws[f"A{excel_row}"].alignment = center_align
        ws[f"A{excel_row}"].border = thin_border

        for idx, vn in enumerate(var_names):
            col = get_column_letter(idx + 2)
            val = row_data[vn]
            cell = ws[f"{col}{excel_row}"]
            cell.value = round(float(val), 6)
            cell.font  = data_font
            cell.fill  = fill_bg
            cell.alignment = center_align
            cell.border = thin_border
            cell.number_format = "0.###"

        # Target column — blank for user to fill
        t_cell = ws[f"{target_col}{excel_row}"]
        t_cell.fill   = PatternFill("solid", start_color="FFFBEB")
        t_cell.border = Border(
            left=Side(style="medium", color=amber),
            right=Side(style="medium", color=amber),
            top=Side(style="thin", color="FDE68A"),
            bottom=Side(style="thin", color="FDE68A"),
        )
        t_cell.alignment = center_align

        # Notes column
        n_cell = ws[f"{notes_col}{excel_row}"]
        n_cell.fill   = fill_bg
        n_cell.border = thin_border
        n_cell.alignment = center_align

    # Column widths
    ws.column_dimensions["A"].width = 7
    for idx in range(len(var_names)):
        ws.column_dimensions[get_column_letter(idx + 2)].width = max(14, len(var_names[idx]) + 3)
    ws.column_dimensions[target_col].width = max(16, len(target_name) + 3)
    ws.column_dimensions[notes_col].width = 20

    # Freeze panes
    ws.freeze_panes = f"A{header_row + 1}"

    # ── Sheet 2: Coded Design ──
    ws2 = wb.create_sheet("Coded Design")
    ws2["A1"] = "Coded Design Matrix (−1 / 0 / +1)"
    ws2["A1"].font = Font(name="Arial", bold=True, size=12, color=dark)
    ws2.row_dimensions[1].height = 22

    headers = ["Run"] + list(var_names) + ["Coded sum check"]
    for cidx, h in enumerate(headers, 1):
        cell = ws2.cell(row=2, column=cidx, value=h)
        cell.font  = header_font
        cell.fill  = PatternFill("solid", start_color=dark)
        cell.alignment = center_align

    # Get coded design
    n_factors = len(var_names)
    coded = box_behnken_design(n_factors, center_pts)
    for ridx, crow in enumerate(coded, 1):
        ws2.cell(row=ridx + 2, column=1, value=ridx).font = data_font
        for cidx, val in enumerate(crow, 2):
            c = ws2.cell(row=ridx + 2, column=cidx, value=int(val))
            c.font = data_font
            c.alignment = center_align
            c.fill = PatternFill("solid", start_color=("FEF3C7" if val == 0 else ("D1FAE5" if val == 1 else "FEE2E2")))
        # sum check
        ws2.cell(row=ridx + 2, column=n_factors + 2,
                 value=f"=SUM({get_column_letter(2)}{ridx+2}:{get_column_letter(n_factors+1)}{ridx+2})"
                 ).font = data_font

    for cidx in range(1, n_factors + 3):
        ws2.column_dimensions[get_column_letter(cidx)].width = 14

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


# ══════════════════════════════════════════════════════════════════════════════
# RSM fitting and ANOVA
# ══════════════════════════════════════════════════════════════════════════════

def fit_rsm(X_natural: pd.DataFrame, y: np.ndarray, var_names):
    """
    Fit a full quadratic response surface model.
    Returns model, poly_features, coded X, and ANOVA table.
    """
    k = len(var_names)
    # Scale each factor to [-1, +1]
    X_coded = pd.DataFrame()
    for vn in var_names:
        col = X_natural[vn]
        mn, mx = col.min(), col.max()
        X_coded[vn] = 2 * (col - mn) / (mx - mn) - 1 if mx > mn else col * 0

    poly = PolynomialFeatures(degree=2, include_bias=True)
    Xp = poly.fit_transform(X_coded)

    model = LinearRegression(fit_intercept=False)
    model.fit(Xp, y)
    y_pred = model.predict(Xp)

    n, p = Xp.shape
    r2 = r2_score(y, y_pred)

    # ANOVA
    SS_tot  = np.sum((y - y.mean()) ** 2)
    SS_reg  = np.sum((y_pred - y.mean()) ** 2)
    SS_res  = np.sum((y - y_pred) ** 2)
    df_reg  = p - 1
    df_res  = n - p
    MS_reg  = SS_reg / df_reg if df_reg > 0 else 0
    MS_res  = SS_res / df_res if df_res > 0 else 1e-12
    F_val   = MS_reg / MS_res
    p_val   = 1 - f_dist.cdf(F_val, df_reg, df_res) if df_res > 0 else 1.0

    # Adjusted R²
    r2_adj = 1 - (1 - r2) * (n - 1) / (n - p) if n > p else r2

    anova = {
        "SS_reg": SS_reg, "SS_res": SS_res, "SS_tot": SS_tot,
        "df_reg": df_reg, "df_res": df_res,
        "MS_reg": MS_reg, "MS_res": MS_res,
        "F": F_val, "p": p_val,
        "R2": r2, "R2_adj": r2_adj, "RMSE": np.sqrt(MS_res),
        "n": n, "p_terms": p,
    }

    return model, poly, X_coded, y_pred, anova


def find_optimum(model, poly, var_names, resolution=40):
    """Grid search for optimum in coded space [-1,1]^k."""
    k = len(var_names)
    axes = [np.linspace(-1, 1, resolution)] * k
    grid = np.array(list(itertools.product(*axes)))
    grid_p = poly.transform(grid)
    preds = model.predict(grid_p)
    best_idx = np.argmax(preds)
    return grid[best_idx], preds[best_idx], preds.min(), preds.max()


# ══════════════════════════════════════════════════════════════════════════════
# Plotting
# ══════════════════════════════════════════════════════════════════════════════

CREAM = "#FAF9F7"
INK   = "#1C1917"
AMBER = "#D97706"
GREEN = "#16A34A"
RED_C = "#DC2626"
BLUE_C= "#2563EB"
MUTED = "#A8A29E"

def mpl_style():
    plt.rcParams.update({
        "figure.facecolor":  CREAM,
        "axes.facecolor":    "#FFFFFF",
        "axes.edgecolor":    "#E7E5E4",
        "axes.labelcolor":   INK,
        "axes.titlecolor":   INK,
        "xtick.color":       MUTED,
        "ytick.color":       MUTED,
        "text.color":        INK,
        "grid.color":        "#F5F4F2",
        "grid.linewidth":    0.8,
        "font.family":       "monospace",
        "axes.spines.top":   False,
        "axes.spines.right": False,
    })


def plot_response_surfaces(model, poly, var_names, X_natural, y,
                           target_name, resolution=60):
    """
    For each pair of factors, plot a 3-D surface + 2-D contour,
    holding all other factors at their center (coded 0).
    """
    mpl_style()
    k = len(var_names)
    pairs = list(itertools.combinations(range(k), 2))
    n_pairs = len(pairs)

    if n_pairs == 0:
        return None

    ncols = min(n_pairs, 3)
    nrows = (n_pairs + ncols - 1) // ncols

    fig = plt.figure(figsize=(ncols * 6.5, nrows * 5.5))
    fig.patch.set_facecolor(CREAM)

    cmap = cm.RdYlGn
    norm_y = Normalize(vmin=y.min(), vmax=y.max())

    # Natural scale bounds for each factor
    nat_min = X_natural.min()
    nat_max = X_natural.max()

    for plot_idx, (i, j) in enumerate(pairs):
        ax = fig.add_subplot(nrows, ncols, plot_idx + 1, projection="3d")
        ax.set_facecolor("#FFFFFF")
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        for pane in [ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane]:
            pane.set_edgecolor("#E7E5E4")

        xi = np.linspace(-1, 1, resolution)
        xj = np.linspace(-1, 1, resolution)
        Xi, Xj = np.meshgrid(xi, xj)

        # Build coded grid: all others at 0
        grid = np.zeros((resolution * resolution, k))
        grid[:, i] = Xi.ravel()
        grid[:, j] = Xj.ravel()
        Xp = poly.transform(grid)
        Z  = model.predict(Xp).reshape(resolution, resolution)

        # Convert coded axes to natural units for labels
        def to_nat(coded_arr, col_idx):
            vn = var_names[col_idx]
            mn = nat_min[vn]; mx = nat_max[vn]
            return mn + (coded_arr + 1) / 2 * (mx - mn)

        Xi_nat = to_nat(Xi, i)
        Xj_nat = to_nat(Xj, j)

        surf = ax.plot_surface(
            Xi_nat, Xj_nat, Z,
            cmap=cmap, norm=norm_y,
            alpha=0.88, linewidth=0, antialiased=True,
            rcount=resolution, ccount=resolution,
        )

        # Scatter actual data points
        x_nat_i = X_natural[var_names[i]].values
        x_nat_j = X_natural[var_names[j]].values
        ax.scatter(x_nat_i, x_nat_j, y,
                   color=INK, s=40, zorder=5, edgecolors="white", linewidth=0.8)

        ax.set_xlabel(var_names[i], fontsize=8, labelpad=6)
        ax.set_ylabel(var_names[j], fontsize=8, labelpad=6)
        ax.set_zlabel(target_name,  fontsize=8, labelpad=6)
        ax.set_title(f"{var_names[i]} × {var_names[j]}", fontsize=10,
                     fontweight="bold", pad=10)
        ax.tick_params(labelsize=7)

        fig.colorbar(surf, ax=ax, shrink=0.4, aspect=8, pad=0.08,
                     label=target_name)

    fig.suptitle(f"Response Surface — {target_name}",
                 fontsize=14, fontweight="bold", y=1.01, color=INK)
    fig.tight_layout()
    return fig


def plot_contours(model, poly, var_names, X_natural, y, target_name, resolution=80):
    """2-D filled contour plots for each factor pair."""
    mpl_style()
    k = len(var_names)
    pairs = list(itertools.combinations(range(k), 2))
    n_pairs = len(pairs)

    ncols = min(n_pairs, 3)
    nrows = (n_pairs + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(ncols * 5, nrows * 4.2),
                             squeeze=False)
    fig.patch.set_facecolor(CREAM)

    nat_min = X_natural.min()
    nat_max = X_natural.max()

    for plot_idx, (i, j) in enumerate(pairs):
        ax = axes[plot_idx // ncols][plot_idx % ncols]

        xi = np.linspace(-1, 1, resolution)
        xj = np.linspace(-1, 1, resolution)
        Xi, Xj = np.meshgrid(xi, xj)

        grid = np.zeros((resolution * resolution, k))
        grid[:, i] = Xi.ravel()
        grid[:, j] = Xj.ravel()
        Xp = poly.transform(grid)
        Z  = model.predict(Xp).reshape(resolution, resolution)

        def to_nat(arr, col_idx):
            vn = var_names[col_idx]
            mn = nat_min[vn]; mx = nat_max[vn]
            return mn + (arr + 1) / 2 * (mx - mn)

        Xi_nat = to_nat(Xi, i)
        Xj_nat = to_nat(Xj, j)

        levels = 18
        cf = ax.contourf(Xi_nat, Xj_nat, Z, levels=levels, cmap="RdYlGn",
                         alpha=0.9, vmin=y.min(), vmax=y.max())
        ax.contour(Xi_nat, Xj_nat, Z, levels=levels // 3,
                   colors="white", linewidths=0.6, alpha=0.5)

        # Actual points
        ax.scatter(X_natural[var_names[i]], X_natural[var_names[j]],
                   c=y, cmap="RdYlGn", vmin=y.min(), vmax=y.max(),
                   s=60, edgecolors=INK, linewidths=1, zorder=5)

        ax.set_xlabel(var_names[i], fontsize=9)
        ax.set_ylabel(var_names[j], fontsize=9)
        ax.set_title(f"{var_names[i]} × {var_names[j]}", fontsize=10,
                     fontweight="bold")
        ax.grid(True, alpha=0.3)
        fig.colorbar(cf, ax=ax, label=target_name, shrink=0.85)

    # Hide unused axes
    for idx in range(n_pairs, nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    fig.suptitle(f"Contour Plots — {target_name}",
                 fontsize=14, fontweight="bold", y=1.01, color=INK)
    fig.tight_layout()
    return fig


def plot_predicted_vs_actual(y, y_pred, target_name):
    mpl_style()
    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor(CREAM)

    mn = min(y.min(), y_pred.min()) * 0.98
    mx = max(y.max(), y_pred.max()) * 1.02
    ax.plot([mn, mx], [mn, mx], "--", color=AMBER, lw=1.8, alpha=0.9, label="Ideal")
    ax.scatter(y, y_pred, color=BLUE_C, s=60, alpha=0.75,
               edgecolors="white", linewidth=0.8, zorder=4)

    r2 = r2_score(y, y_pred)
    ax.set_xlabel(f"Actual {target_name}", fontsize=10)
    ax.set_ylabel(f"Predicted {target_name}", fontsize=10)
    ax.set_title(f"Predicted vs Actual  ·  R² = {r2:.4f}", fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.4)
    fig.tight_layout()
    return fig


def plot_main_effects(model, poly, var_names, target_name, resolution=50):
    """Main effect plots: vary one factor at a time, others at coded 0."""
    mpl_style()
    k = len(var_names)
    fig, axes = plt.subplots(1, k, figsize=(k * 3.8, 3.8), squeeze=False)
    fig.patch.set_facecolor(CREAM)

    xi = np.linspace(-1, 1, resolution)
    for idx, vn in enumerate(var_names):
        ax = axes[0][idx]
        grid = np.zeros((resolution, k))
        grid[:, idx] = xi
        Z = model.predict(poly.transform(grid))

        ax.fill_between(xi, Z, alpha=0.12, color=BLUE_C)
        ax.plot(xi, Z, color=BLUE_C, lw=2)
        ax.axvline(0, color=MUTED, lw=0.8, linestyle=":")
        ax.set_xlabel(f"{vn} (coded)", fontsize=9)
        ax.set_ylabel(target_name if idx == 0 else "", fontsize=9)
        ax.set_title(vn, fontsize=10, fontweight="bold")
        ax.grid(True, alpha=0.35)
        ax.set_xticks([-1, 0, 1])
        ax.set_xticklabels(["Low", "Center", "High"], fontsize=8)

    fig.suptitle("Main Effects Plot", fontsize=13, fontweight="bold",
                 y=1.02, color=INK)
    fig.tight_layout()
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# HTML helpers
# ══════════════════════════════════════════════════════════════════════════════

def metric_tiles_html(metrics: dict) -> str:
    colour_map = {"R²": "amber", "R² adj": "amber", "RMSE": "red",
                  "F-value": "blue", "p-value": "green", "Runs": ""}
    tiles = ""
    for k, v in metrics.items():
        cls = colour_map.get(k, "")
        if isinstance(v, float):
            fmt = f"{v:.4f}" if abs(v) < 10000 else f"{v:.2e}"
        else:
            fmt = str(v)
        tiles += f"""
        <div class="metric-tile">
            <div class="mt-label">{k}</div>
            <div class="mt-value {cls}">{fmt}</div>
        </div>"""
    return f'<div class="metric-grid">{tiles}</div>'


def anova_html(anova: dict) -> str:
    sig = "✓ significant" if anova["p"] < 0.05 else "✗ not significant"
    sig_cls = "sig" if anova["p"] < 0.05 else "not-sig"
    return f"""
    <table class="anova-table">
      <thead>
        <tr>
          <th>Source</th><th>SS</th><th>df</th>
          <th>MS</th><th>F</th><th>p-value</th><th>Verdict</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>Regression</strong></td>
          <td>{anova['SS_reg']:.4f}</td><td>{anova['df_reg']}</td>
          <td>{anova['MS_reg']:.4f}</td>
          <td>{anova['F']:.3f}</td>
          <td>{anova['p']:.4f}</td>
          <td class="{sig_cls}">{sig}</td>
        </tr>
        <tr>
          <td>Residual</td>
          <td>{anova['SS_res']:.4f}</td><td>{anova['df_res']}</td>
          <td>{anova['MS_res']:.4f}</td>
          <td>—</td><td>—</td><td>—</td>
        </tr>
        <tr>
          <td><strong>Total</strong></td>
          <td>{anova['SS_tot']:.4f}</td>
          <td>{anova['df_reg'] + anova['df_res']}</td>
          <td>—</td><td>—</td><td>—</td><td>—</td>
        </tr>
      </tbody>
    </table>"""


# ══════════════════════════════════════════════════════════════════════════════
# UI
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<div class="title-block">
  <h1>🧪 Box-Behnken DoE</h1>
  <p>Design your experiment · run it · upload results · analyse the response surface</p>
</div>
""", unsafe_allow_html=True)

# ── Tabs: Phase 1 | Phase 2 ────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["📐 Phase 1 — Design", "📊 Phase 2 — Analysis"])

# ════════════════════════════════════════════════════════════════════
# PHASE 1 — Design generation
# ════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown('<div class="step-pill active"><span class="dot"></span>STEP 1 — Define your experiment</div>', unsafe_allow_html=True)

    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.markdown('<div class="section-title">Experiment settings</div>', unsafe_allow_html=True)

        target_name = st.text_input("Target variable name", value="Response",
                                    help="The output you will measure (e.g. Yield, Conversion, Hardness)")

        n_factors = st.selectbox("Number of factors (variables)", [3, 4, 5, 6, 7], index=0,
                                 help="Box-Behnken supports 3–7 factors.")

        center_pts = st.slider("Center point replicates", 1, 5, 3,
                               help="Replicates at the center of the design space. 3 is standard.")

        # Preview run count
        n_runs = len(box_behnken_design(n_factors, center_pts))
        st.markdown(f"""
        <div class="info-card">
            <div class="label">Total experimental runs</div>
            <div class="value">{n_runs}</div>
        </div>
        """, unsafe_allow_html=True)

    with col_right:
        st.markdown('<div class="section-title">Factor definitions</div>', unsafe_allow_html=True)

        var_names = []
        low_vals  = []
        high_vals = []

        defaults = [
            ("Temperature (°C)", 60.0, 120.0),
            ("Pressure (bar)",   1.0,  5.0),
            ("Time (min)",       10.0, 60.0),
            ("Concentration (%)",5.0,  20.0),
            ("pH",               4.0,  8.0),
            ("Flow rate (L/h)",  0.5,  2.0),
            ("Catalyst (%)",     0.1,  2.0),
        ]

        for fi in range(n_factors):
            d_name, d_low, d_high = defaults[fi] if fi < len(defaults) else (f"Factor {fi+1}", 0.0, 1.0)
            c1, c2, c3 = st.columns([2, 1, 1])
            vn = c1.text_input(f"Factor {fi+1} name", value=d_name, key=f"vn_{fi}", label_visibility="collapsed")
            lo = c2.number_input("Low", value=d_low,  key=f"lo_{fi}", label_visibility="collapsed")
            hi = c3.number_input("High", value=d_high, key=f"hi_{fi}", label_visibility="collapsed")

            if lo >= hi:
                st.warning(f"⚠️ Factor '{vn}': Low value must be less than High value.")
            var_names.append(vn)
            low_vals.append(lo)
            high_vals.append(hi)

    st.markdown("---")

    if st.button("⚗️ Generate Design Matrix & Download Excel", use_container_width=True, type="primary"):
        invalid = [v for v, lo, hi in zip(var_names, low_vals, high_vals) if lo >= hi]
        if invalid:
            st.error(f"Please fix factor bounds for: {', '.join(invalid)}")
        else:
            coded  = box_behnken_design(n_factors, center_pts)
            nat_df = pd.DataFrame(
                [[coded_to_natural(coded[r, c], low_vals[c], high_vals[c])
                  for c in range(n_factors)]
                 for r in range(len(coded))],
                columns=var_names
            )

            xlsx_bytes = build_excel(nat_df, var_names, low_vals, high_vals,
                                     center_pts, target_name)

            st.success(f"✅ Design generated: **{len(coded)} runs**, {n_factors} factors, {center_pts} center points.")

            col_a, col_b = st.columns(2)
            with col_a:
                st.download_button(
                    label="⬇️ Download Experimental Plan (.xlsx)",
                    data=xlsx_bytes,
                    file_name=f"BBD_{n_factors}factors_{len(coded)}runs.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                )
            with col_b:
                st.markdown("""
                <div class="info-card">
                    <div class="label">Next step</div>
                    <div style="font-size:0.88rem; color:#57534e;">
                        Fill the highlighted <strong>Response</strong> column with your
                        experimental results, then switch to <strong>Phase 2 — Analysis</strong>.
                    </div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown('<div class="section-title">Preview — Natural units</div>', unsafe_allow_html=True)
            preview = nat_df.copy()
            preview.insert(0, "Run", range(1, len(nat_df) + 1))
            preview[target_name] = ""
            st.dataframe(preview, use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════════════════════
# PHASE 2 — Analysis
# ════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="step-pill active"><span class="dot"></span>STEP 2 — Upload filled results & analyse</div>', unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Upload your filled experimental plan (.xlsx or .csv)",
        type=["xlsx", "xls", "csv"],
        help="The file must contain your factor columns and at least one numeric response column."
    )

    if uploaded is None:
        st.markdown("""
        <div style='text-align:center; padding:3.5rem 2rem; color:#d6d3d1;
                    border: 1.5px dashed #e7e5e4; border-radius:10px; margin-top:1rem;'>
            <div style='font-size:2.8rem; margin-bottom:0.8rem;'>📋</div>
            <div style='font-size:1rem; color:#78716c;'>
                Complete Phase 1 · run your experiments · upload the filled Excel here
            </div>
        </div>
        """, unsafe_allow_html=True)
        st.stop()

    # Load
    try:
        if uploaded.name.endswith(".csv"):
            df = pd.read_csv(uploaded)
        else:
            df = pd.read_excel(uploaded)
        df = df.dropna(how="all")
        # Drop "Run" and "Notes" columns automatically
        df = df[[c for c in df.columns if c.lower() not in ("run", "notes", "coded sum check")]]
    except Exception as e:
        st.error(f"Could not read file: {e}")
        st.stop()

    st.markdown(f"""
    <div class="info-card">
        <div class="label">File loaded</div>
        <div style="font-size:0.9rem; color:#57534e;">
            <strong>{uploaded.name}</strong> · {df.shape[0]} rows · {df.shape[1]} columns
        </div>
    </div>
    """, unsafe_allow_html=True)

    with st.expander("🔍 Preview data"):
        st.dataframe(df.head(10), use_container_width=True)

    # Select target
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    if len(numeric_cols) < 2:
        st.error("Need at least 2 numeric columns (factors + response).")
        st.stop()

    target_col = st.selectbox("Select the response (target) column", numeric_cols,
                               index=len(numeric_cols) - 1)

    factor_cols = st.multiselect(
        "Select factor columns",
        options=[c for c in numeric_cols if c != target_col],
        default=[c for c in numeric_cols if c != target_col],
    )

    if len(factor_cols) < 3:
        st.warning("Box-Behnken analysis requires at least 3 factor columns.")
        st.stop()

    run_analysis = st.button("🔬 Run RSM Analysis", use_container_width=True, type="primary")
    if not run_analysis:
        st.stop()

    # ── Fit ──────────────────────────────────────────────────────────
    sub = df[factor_cols + [target_col]].dropna()
    if len(sub) < len(factor_cols) + 3:
        st.error(f"Not enough complete rows ({len(sub)}) for {len(factor_cols)} factors. Fill more response values.")
        st.stop()

    X_nat = sub[factor_cols]
    y     = sub[target_col].values.astype(float)

    with st.spinner("Fitting response surface model…"):
        model, poly, X_coded, y_pred, anova = fit_rsm(X_nat, y, factor_cols)
        best_coded, best_pred, y_min, y_max = find_optimum(model, poly, factor_cols)

    # ── KPIs ─────────────────────────────────────────────────────────
    st.markdown('<div class="section-title">Model Summary</div>', unsafe_allow_html=True)
    st.markdown(metric_tiles_html({
        "Runs":    len(y),
        "R²":      anova["R2"],
        "R² adj":  anova["R2_adj"],
        "RMSE":    anova["RMSE"],
        "F-value": anova["F"],
        "p-value": anova["p"],
    }), unsafe_allow_html=True)

    # ── ANOVA table ───────────────────────────────────────────────────
    st.markdown('<div class="section-title">ANOVA Table</div>', unsafe_allow_html=True)
    st.markdown(anova_html(anova), unsafe_allow_html=True)

    # ── Optimum ───────────────────────────────────────────────────────
    st.markdown('<div class="section-title">Predicted Optimum</div>', unsafe_allow_html=True)
    opt_data = {factor_cols[i]: round(coded_to_natural(
        best_coded[i],
        X_nat[factor_cols[i]].min(),
        X_nat[factor_cols[i]].max()
    ), 4) for i in range(len(factor_cols))}
    opt_data[f"Predicted {target_col}"] = round(float(best_pred), 4)
    opt_df = pd.DataFrame([opt_data])
    st.dataframe(opt_df, use_container_width=True, hide_index=True)

    # ── Plots ─────────────────────────────────────────────────────────
    st.markdown('<div class="section-title">Predicted vs Actual</div>', unsafe_allow_html=True)
    fig_pva = plot_predicted_vs_actual(y, y_pred, target_col)
    st.pyplot(fig_pva, use_container_width=True)
    plt.close(fig_pva)

    st.markdown('<div class="section-title">Main Effects</div>', unsafe_allow_html=True)
    fig_me = plot_main_effects(model, poly, factor_cols, target_col)
    st.pyplot(fig_me, use_container_width=True)
    plt.close(fig_me)

    st.markdown('<div class="section-title">Response Surface (3-D)</div>', unsafe_allow_html=True)
    with st.spinner("Rendering 3-D surfaces…"):
        fig_3d = plot_response_surfaces(model, poly, factor_cols, X_nat, y, target_col)
    if fig_3d:
        st.pyplot(fig_3d, use_container_width=True)
        plt.close(fig_3d)

    st.markdown('<div class="section-title">Contour Plots (2-D)</div>', unsafe_allow_html=True)
    with st.spinner("Rendering contour plots…"):
        fig_ct = plot_contours(model, poly, factor_cols, X_nat, y, target_col)
    st.pyplot(fig_ct, use_container_width=True)
    plt.close(fig_ct)

    # ── Download predictions ───────────────────────────────────────────
    st.markdown("---")
    results_df = sub.copy()
    results_df["Predicted"] = y_pred
    results_df["Residual"]  = y - y_pred
    buf = io.BytesIO()
    results_df.to_excel(buf, index=False)
    st.download_button(
        label="⬇️ Download predictions + residuals (.xlsx)",
        data=buf.getvalue(),
        file_name=f"{uploaded.name.rsplit('.',1)[0]}_rsm_results.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )