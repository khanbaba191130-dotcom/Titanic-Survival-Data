import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import pandas as pd
import numpy as np

# ── Global palette ─────────────────────────────────────────────────────────────
PALETTE       = ["#1F6FEB", "#E85D04", "#38B000", "#9B2226", "#7209B7", "#F4A261"]
SURVIVED_PAL  = {0: "#E85D04", 1: "#1F6FEB"}
SURVIVED_LBLS = {0: "Did Not Survive", 1: "Survived"}
BG            = "#0D1117"
GRID_CLR      = "#21262D"
TEXT_CLR      = "#E6EDF3"

def _style(ax, title: str, xlabel: str = "", ylabel: str = ""):
    ax.set_facecolor(BG)
    ax.figure.set_facecolor(BG)
    ax.set_title(title, color=TEXT_CLR, fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, color=TEXT_CLR, fontsize=10)
    ax.set_ylabel(ylabel, color=TEXT_CLR, fontsize=10)
    ax.tick_params(colors=TEXT_CLR)
    ax.spines["bottom"].set_color(GRID_CLR)
    ax.spines["left"].set_color(GRID_CLR)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, color=GRID_CLR, linewidth=0.5)
    ax.set_axisbelow(True)

def _new_fig(figsize=(7, 4)):
    fig, ax = plt.subplots(figsize=figsize, facecolor=BG)
    return fig, ax

# ── 1. Pie Chart ───────────────────────────────────────────────────────────────
def pie_survival(df: pd.DataFrame):
    if "Survived" not in df.columns or df.empty:
        return None
    counts = df["Survived"].value_counts()
    fig, ax = _new_fig((5, 5))
    wedges, texts, autotexts = ax.pie(
        counts,
        labels=[SURVIVED_LBLS.get(i, str(i)) for i in counts.index],
        colors=[SURVIVED_PAL.get(i, PALETTE[i % len(PALETTE)]) for i in counts.index],
        autopct="%1.1f%%",
        startangle=140,
        textprops={"color": TEXT_CLR},
        wedgeprops={"edgecolor": BG, "linewidth": 2},
    )
    for at in autotexts:
        at.set_color(BG)
        at.set_fontweight("bold")
    ax.set_facecolor(BG)
    fig.set_facecolor(BG)
    ax.set_title("Survival Distribution", color=TEXT_CLR, fontsize=13, fontweight="bold")
    return fig

# ── 2. Histogram – Age distribution ───────────────────────────────────────────
def histogram_age(df: pd.DataFrame):
    if "Age" not in df.columns or df.empty:
        return None
    fig, ax = _new_fig()
    survival_in_data = df["Survived"].unique() if "Survived" in df.columns else []
    if len(survival_in_data) > 0:
        for s_val, color in SURVIVED_PAL.items():
            subset = df[df["Survived"] == s_val]["Age"].dropna()
            if not subset.empty:
                ax.hist(subset, bins=25, alpha=0.7, color=color,
                        label=SURVIVED_LBLS[s_val], edgecolor=BG)
        ax.legend(facecolor=BG, labelcolor=TEXT_CLR, edgecolor=GRID_CLR)
    else:
        ax.hist(df["Age"].dropna(), bins=25, color=PALETTE[0], edgecolor=BG)
    _style(ax, "Age Distribution by Survival", "Age", "Count")
    return fig

# ── 3. Line Chart – Survival rate by Age group ────────────────────────────────
def line_survival_by_age(df: pd.DataFrame):
    if "Age" not in df.columns or "Survived" not in df.columns or df.empty:
        return None
    temp = df.copy()
    temp["AgeBin"] = pd.cut(temp["Age"], bins=range(0, 85, 5))
    rate = temp.groupby("AgeBin", observed=True)["Survived"].mean().reset_index()
    rate["AgeMid"] = rate["AgeBin"].apply(lambda x: x.mid if hasattr(x, "mid") else np.nan)
    fig, ax = _new_fig()
    ax.plot(rate["AgeMid"], rate["Survived"], color=PALETTE[0],
            linewidth=2.5, marker="o", markersize=5)
    ax.fill_between(rate["AgeMid"], rate["Survived"], alpha=0.15, color=PALETTE[0])
    _style(ax, "Survival Rate Across Age Groups", "Age (midpoint)", "Survival Rate")
    ax.set_ylim(0, 1)
    return fig

# ── 4. Bar Chart – Survival by Passenger Class ────────────────────────────────
def bar_survival_by_class(df: pd.DataFrame):
    if "Pclass" not in df.columns or "Survived" not in df.columns or df.empty:
        return None
    rate = df.groupby("Pclass")["Survived"].mean().reset_index()
    fig, ax = _new_fig()
    bars = ax.bar(rate["Pclass"].astype(str).map({"1": "1st Class", "2": "2nd Class", "3": "3rd Class"}),
                  rate["Survived"], color=PALETTE[:3], edgecolor=BG, linewidth=1.5)
    for bar, val in zip(bars, rate["Survived"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.1%}", ha="center", va="bottom", color=TEXT_CLR, fontsize=10)
    _style(ax, "Survival Rate by Passenger Class", "Class", "Survival Rate")
    ax.set_ylim(0, 1)
    return fig

# ── 5. Scatter Plot – Age vs Fare ──────────────────────────────────────────────
def scatter_age_fare(df: pd.DataFrame):
    if "Age" not in df.columns or "Fare" not in df.columns or df.empty:
        return None
    fig, ax = _new_fig((7, 4.5))
    for s_val, color in SURVIVED_PAL.items():
        subset = df[df["Survived"] == s_val] if "Survived" in df.columns else df
        ax.scatter(subset["Age"], subset["Fare"], alpha=0.5, c=color,
                   s=30, label=SURVIVED_LBLS.get(s_val, ""),
                   edgecolors="none")
    if "Survived" in df.columns:
        ax.legend(facecolor=BG, labelcolor=TEXT_CLR, edgecolor=GRID_CLR)
    _style(ax, "Age vs Fare (coloured by Survival)", "Age", "Fare (£)")
    return fig

# ── 6. Box Plot – Fare by Passenger Class ──────────────────────────────────────
def box_fare_by_class(df: pd.DataFrame):
    if "Pclass" not in df.columns or "Fare" not in df.columns or df.empty:
        return None
    fig, ax = _new_fig()
    groups = [df[df["Pclass"] == c]["Fare"].dropna().values for c in sorted(df["Pclass"].unique())]
    bp = ax.boxplot(groups, patch_artist=True,
                    medianprops={"color": TEXT_CLR, "linewidth": 2},
                    whiskerprops={"color": GRID_CLR},
                    capprops={"color": GRID_CLR},
                    flierprops={"markerfacecolor": PALETTE[1], "alpha": 0.4, "markersize": 3})
    for patch, color in zip(bp["boxes"], PALETTE):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)
    ax.set_xticklabels([f"{c} Class" for c in sorted(df["Pclass"].unique())])
    _style(ax, "Fare Distribution by Passenger Class", "Class", "Fare (£)")
    return fig

# ── 7. Heatmap – Correlation matrix ───────────────────────────────────────────
def heatmap_correlation(df: pd.DataFrame):
    numeric = df.select_dtypes(include=np.number)
    if numeric.shape[1] < 2 or df.empty:
        return None
    corr = numeric.corr()
    fig, ax = plt.subplots(figsize=(7, 5), facecolor=BG)
    sns.heatmap(corr, ax=ax, annot=True, fmt=".2f",
                cmap="coolwarm", linewidths=0.5, linecolor=BG,
                annot_kws={"size": 9, "color": TEXT_CLR},
                cbar_kws={"shrink": 0.8})
    ax.set_facecolor(BG)
    ax.tick_params(colors=TEXT_CLR, labelsize=8)
    ax.set_title("Feature Correlation Heatmap", color=TEXT_CLR,
                 fontsize=13, fontweight="bold", pad=10)
    ax.spines[:].set_visible(False)
    fig.set_facecolor(BG)
    cbar = ax.collections[0].colorbar
    cbar.ax.yaxis.set_tick_params(color=TEXT_CLR)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=TEXT_CLR)
    return fig

# ── 8. Area Chart – Cumulative survivors by Age ───────────────────────────────
def area_cumulative_survivors(df: pd.DataFrame):
    if "Age" not in df.columns or "Survived" not in df.columns or df.empty:
        return None
    temp = df.sort_values("Age")
    temp["CumSurvived"]    = (temp["Survived"] == 1).cumsum()
    temp["CumNotSurvived"] = (temp["Survived"] == 0).cumsum()
    fig, ax = _new_fig()
    ax.fill_between(temp["Age"], temp["CumSurvived"],
                    alpha=0.6, color=PALETTE[0], label="Survived")
    ax.fill_between(temp["Age"], temp["CumNotSurvived"],
                    alpha=0.4, color=PALETTE[1], label="Did Not Survive")
    ax.legend(facecolor=BG, labelcolor=TEXT_CLR, edgecolor=GRID_CLR)
    _style(ax, "Cumulative Outcomes Over Age", "Age", "Cumulative Count")
    return fig

# ── 9. Count Plot – Passengers by Sex ─────────────────────────────────────────
def count_sex(df: pd.DataFrame):
    if "Sex" not in df.columns or df.empty:
        return None
    fig, ax = _new_fig()
    order = df["Sex"].value_counts().index.tolist()
    if "Survived" in df.columns:
        survived_counts = (df.groupby(["Sex", "Survived"])
                           .size().reset_index(name="Count"))
        x = np.arange(len(order))
        w = 0.35
        for i, (s_val, color) in enumerate(SURVIVED_PAL.items()):
            vals = [survived_counts.query("Sex==@sex and Survived==@s_val")["Count"].sum()
                    for sex in order]
            ax.bar(x + i * w, vals, w, color=color, label=SURVIVED_LBLS[s_val],
                   edgecolor=BG)
        ax.set_xticks(x + w / 2)
        ax.set_xticklabels([s.capitalize() for s in order])
        ax.legend(facecolor=BG, labelcolor=TEXT_CLR, edgecolor=GRID_CLR)
    else:
        counts = df["Sex"].value_counts()
        ax.bar([s.capitalize() for s in counts.index], counts.values,
               color=PALETTE[:len(counts)], edgecolor=BG)
    _style(ax, "Passenger Count by Sex", "Sex", "Count")
    return fig

# ── 10. Violin Plot – Age by Class & Survival ─────────────────────────────────
def violin_age_class(df: pd.DataFrame):
    if "Age" not in df.columns or "Pclass" not in df.columns or df.empty:
        return None
    fig, ax = plt.subplots(figsize=(7, 4.5), facecolor=BG)
    hue_col = "Survived" if "Survived" in df.columns else None
    palette  = {0: PALETTE[1], 1: PALETTE[0]} if hue_col else PALETTE
    sns.violinplot(
        data=df, x="Pclass", y="Age",
        hue=hue_col, split=True if hue_col else False,
        palette=palette, ax=ax, inner="quartile",
        linewidth=0.8
    )
    ax.set_facecolor(BG)
    fig.set_facecolor(BG)
    ax.set_title("Age Distribution by Class & Survival", color=TEXT_CLR,
                 fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("Passenger Class", color=TEXT_CLR)
    ax.set_ylabel("Age", color=TEXT_CLR)
    ax.tick_params(colors=TEXT_CLR)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color(GRID_CLR)
    ax.spines["left"].set_color(GRID_CLR)
    ax.yaxis.grid(True, color=GRID_CLR, linewidth=0.5)
    ax.set_axisbelow(True)
    if ax.get_legend():
        ax.get_legend().remove()
    if hue_col:
        patches = [mpatches.Patch(color=PALETTE[1], label="Did Not Survive"),
                   mpatches.Patch(color=PALETTE[0], label="Survived")]
        ax.legend(handles=patches, facecolor=BG, labelcolor=TEXT_CLR, edgecolor=GRID_CLR)
    return fig
