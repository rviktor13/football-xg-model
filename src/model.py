"""xG modellek tanítása, kiértékelése és az ábrák elkészítése."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from data import load_shots
from pitch import draw_half_pitch

FEATURES = ["distance", "angle", "header", "first_time", "under_pressure",
            "free_kick", "counter", "defenders", "gk_distance"]
IMG = Path("images")
BG, FG, GREEN, BLUE = "#0d1117", "#e6edf3", "#3fb950", "#58a6ff"
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": FG, "axes.labelcolor": FG, "xtick.color": FG, "ytick.color": FG,
    "axes.edgecolor": "#30363d", "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 11, "savefig.dpi": 160, "savefig.bbox": "tight"})

def save(fig, name):
    fig.savefig(IMG / name)
    plt.close(fig)

def main():
    IMG.mkdir(exist_ok=True)
    df = load_shots()
    train, test = df[df.split == "train"].copy(), df[df.split == "test"].copy()
    models = {
        "Logisztikus regresszió": make_pipeline(
            SimpleImputer(), StandardScaler(), LogisticRegression(max_iter=1000)),
        "Gradient boosting": HistGradientBoostingClassifier(
            learning_rate=0.03, max_iter=300, max_leaf_nodes=15,
            min_samples_leaf=100, early_stopping=False, random_state=42),
    }
    preds = {}
    for name, m in models.items():
        m.fit(train[FEATURES], train.goal)
        preds[name] = m.predict_proba(test[FEATURES])[:, 1]
    preds["Konstans (átlag)"] = np.full(len(test), train.goal.mean())
    preds["StatsBomb xG (referencia)"] = test.statsbomb_xg.values
    res = pd.DataFrame({n: {"log_loss": log_loss(test.goal, p),
                            "brier": brier_score_loss(test.goal, p),
                            "roc_auc": roc_auc_score(test.goal, p)}
                        for n, p in preds.items()}).T.sort_values("log_loss")
    print(res.round(4))
    res.round(4).to_csv("results.csv", index_label="model")

    # 1) kalibráció
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.plot([0, .7], [0, .7], "--", color="#8b949e", label="tökéletes")
    for name, c in [("Logisztikus regresszió", BLUE), ("Gradient boosting", GREEN),
                    ("StatsBomb xG (referencia)", "#f78166")]:
        obs, pred = calibration_curve(test.goal, preds[name], n_bins=8, strategy="quantile")
        ax.plot(pred, obs, "o-", color=c, label=name)
    ax.set(xlabel="Előrejelzett gólvalószínűség", ylabel="Tényleges gólarány",
           title="Kalibráció a teszthalmazon (VB 2022 + Eb 2024)")
    ax.legend(frameon=False)
    save(fig, "calibration.png")

    # 2) jellemzők meghatározása
    gb = models["Gradient boosting"]
    imp = permutation_importance(gb, test[FEATURES], test.goal, scoring="neg_log_loss",
                                 n_repeats=10, random_state=42)
    order = np.argsort(imp.importances_mean)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(np.array(FEATURES)[order], imp.importances_mean[order], color=GREEN)
    ax.set(title="Mi számít egy lövésnél?", xlabel="Log loss romlás a jellemző összekeverésekor")
    save(fig, "feature_importance.png")

    # 3) top scorers
    train["xg"] = cross_val_predict(gb, train[FEATURES], train.goal, groups=train.match_id,
                                    cv=GroupKFold(5), method="predict_proba")[:, 1]
    players = train.groupby("player").agg(shots=("goal", "size"), goals=("goal", "sum"),
                                          xg=("xg", "sum"))
    players["diff"] = players.goals - players.xg
    players.sort_values("diff", ascending=False).round(2).to_csv("players_2015_16.csv")
    top = players[players.shots >= 50].nlargest(12, "diff").iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(top.index, top["diff"], color=GREEN)
    for i, r in enumerate(top.itertuples()):
        ax.text(r.diff + .1, i, f"{r.goals} gól / {r.xg:.1f} xG", va="center", fontsize=9)
    ax.set_xlim(0, top["diff"].max() * 1.3)
    ax.set(title="Ki lőtt többet a vártnál? (top 5 liga, 2015/16)",
           xlabel="Gól − xG (büntetők nélkül, min. 50 lövés)")
    save(fig, "top_finishers.png")

    # 4) Suarez lövéstérképe
    star = top.index[-1]
    s = train[train.player == star]
    fig, ax = plt.subplots(figsize=(8, 6.5))
    draw_half_pitch(ax)
    for goal, c, label in [(0, BLUE, "nincs gól"), (1, GREEN, "gól")]:
        d = s[s.goal == goal]
        ax.scatter(d.y, d.x, s=25 + d.xg * 500, c=c, alpha=.45 if not goal else .9,
                   edgecolors=FG, linewidths=.5, label=label, zorder=4)
    ax.legend(loc="lower left", frameon=False, markerscale=.8)
    ax.set_title(f"{star}: {int(s.goal.sum())} gól, {s.xg.sum():.1f} xG, {len(s)} lövés\n"
                 "a kör mérete = xG", fontsize=12)
    save(fig, "shot_map.png")

    # 5) xG-térkép: egy védővel, a gólvonalon középen álló kapussal
    ys, xs = np.meshgrid(np.linspace(0, 80, 161), np.linspace(60, 119.5, 120))
    grid = pd.DataFrame({"x": xs.ravel(), "y": ys.ravel()})
    dx, dy = 120 - grid.x, grid.y - 40
    grid["distance"] = np.hypot(dx, dy)
    grid["angle"] = np.abs(np.arctan2(44 - grid.y, dx) - np.arctan2(36 - grid.y, dx))
    for f in ["header", "first_time", "under_pressure", "free_kick", "counter"]:
        grid[f] = 0
    grid["defenders"], grid["gk_distance"] = 1, 1.5
    z = models["Logisztikus regresszió"].predict_proba(grid[FEATURES])[:, 1].reshape(xs.shape)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.pcolormesh(ys, xs, z, cmap="magma", shading="gouraud")
    draw_half_pitch(ax, color="white")
    fig.colorbar(im, ax=ax, shrink=.7, label="xG")
    ax.set_title("Honnan érdemes lőni? (logisztikus modell)")
    save(fig, "xg_heatmap.png")

    print(top.iloc[::-1].round(2))

if __name__ == "__main__":
    main()
