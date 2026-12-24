"""Vẽ Hình 7.1, 7.2, 8.1 của báo cáo v4 từ mô hình, đồ thị Neo4j và Q-table hiện tại (cần Neo4j đang chạy).

Chạy từ thư mục gốc: .venv/bin/python docs/figures/make_figures.py
"""
import csv
import sys
import textwrap
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import joblib
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib import patheffects
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

from src.config import settings
from src.models.datasets import DATASETS, load_dataframe
from src.models.deep_mlp import MLPRisk
from src.models.qlearning_treatment import DiabetesQLearningEngine
from src.models.tabular_ml import GradientBoostingRisk
from src.storage.db import engine
from src.storage.graph_store import neo4j_driver

OUT = Path(__file__).parent
COLORS = {"Disease": "#d62728", "RiskFactor": "#ff7f0e", "Test": "#1f77b4", "Complication": "#b8860b",
          "Drug": "#9467bd", "Intervention": "#2ca02c"}
REL_COLORS = {"TREATED_BY": "#2ca02c", "CAUSES": "#8c564b", "HAS_RISK_FACTOR": "#ff7f0e", "CONTRAINDICATED_IN": "#d62728",
              "DIAGNOSED_BY": "#1f77b4", "SCREENED_BY": "#17becf", "PREVENTED_BY": "#e377c2"}


def roc_pr():
    spec = DATASETS["nhanes"]
    df = load_dataframe(spec, engine)
    X, y = df[spec.features].astype(float), df[spec.label].astype(int)
    _, te = train_test_split(df.index, test_size=0.20, random_state=42, stratify=y)  # như notebook 09
    X, y = X.loc[te], y.loc[te].to_numpy()
    preds = {}
    for n, f in [("Logistic Regression", "logistic_regression.joblib"), ("Random Forest", "random_forest.joblib"),
                 ("Extra Trees", "extra_trees.joblib")]:
        m = joblib.load(settings.model_dir / f)
        preds[n] = m.predict_proba(X[m.feature_names_in_])[:, 1]  # ba mô hình này học trước khi có sleep_hours
    preds["GBDT"] = GradientBoostingRisk.load(spec).predict_proba(X)
    preds["MLP"] = MLPRisk.load(spec).predict_proba(X)
    preds["Ensemble GBDT + MLP"] = (preds["GBDT"] + preds["MLP"]) / 2
    board = [float(r["ROC-AUC"]) for r in csv.DictReader(open(settings.model_dir / "evaluation_leaderboard.csv"))]
    got = sorted((round(roc_auc_score(y, p), 4) for p in preds.values()), reverse=True)
    assert np.allclose(got, board, atol=2e-4), (got, board)  # hình phải khớp Bảng 7.1

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6))
    for n, p in preds.items():
        lw = 2.4 if n.startswith("Ens") else 1.2
        fpr, tpr, _ = roc_curve(y, p)
        a.plot(fpr, tpr, lw=lw, label=f"{n} ({roc_auc_score(y, p):.3f})")
        pr, rc, _ = precision_recall_curve(y, p)
        b.plot(rc, pr, lw=lw, label=f"{n} ({average_precision_score(y, p):.3f})")
    a.plot([0, 1], [0, 1], "k--", lw=0.8)
    b.axhline(y.mean(), color="k", ls="--", lw=0.8)
    a.set(title="Đường ROC (AUC)", xlabel="Tỷ lệ dương tính giả", ylabel="Độ nhạy")
    b.set(title="Đường Precision–Recall (AP)", xlabel="Recall", ylabel="Precision")
    for ax in (a, b):
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "v4_roc_pr.pdf")


def knowledge_graph():
    with neo4j_driver().session() as s:
        rows = sorted((r["h"], r["hl"], r["t"], r["tl"], r["r"]) for r in s.run(
            "MATCH (h)-[r]->(t) RETURN h.name AS h, labels(h)[0] AS hl, t.name AS t, labels(t)[0] AS tl, type(r) AS r"))
    g = nx.MultiDiGraph()
    g.add_edges_from(((hl, h), (tl, t), {"rel": r}) for h, hl, t, tl, r in rows)  # khóa (loại, tên): có tên trùng ở hai loại
    assert (len(g), g.number_of_edges()) == (69, 104), (len(g), g.number_of_edges())  # số ghi trong báo cáo
    nodes, W, H = list(g), 9.6, 13.2  # kích thước hình (inch), 1 đơn vị tọa độ = 1 inch
    label = {n: textwrap.fill(n[1], 16) for n in nodes}
    radius = {n: 0.10 + 0.027 * min(g.degree(n), 24) ** 0.75 for n in nodes}
    init = nx.kamada_kawai_layout(nx.Graph(g))
    p = np.array([init[n] for n in nodes])
    p = (p - p.min(0)) / np.ptp(p, axis=0) * [W - 1.4, H - 2.2] + [0.7, 0.8]
    # Đẩy các ô (nút + nhãn bên dưới) ra xa nhau cho tới khi không còn chồng
    half_w = np.array([max(radius[n], 0.036 * max(map(len, label[n].split("\n")))) + 0.05 for n in nodes])
    text_h = np.array([0.15 * (label[n].count("\n") + 1) for n in nodes])
    r = np.array([radius[n] for n in nodes])
    half_h, shift = r + text_h / 2 + 0.06, text_h / 2
    for _ in range(4000):
        c = p - np.c_[np.zeros(len(p)), shift]
        d = c[:, None] - c[None]
        over = np.stack([half_w[:, None] + half_w - abs(d[..., 0]), half_h[:, None] + half_h - abs(d[..., 1])], -1)
        hit = (over > 0).all(-1) & ~np.eye(len(p), dtype=bool)
        if not (over > 0.01).all(-1)[~np.eye(len(p), dtype=bool)].any():
            break
        x_first = over[..., 0] < over[..., 1]
        sign = np.where(d >= 0, 1, -1)
        p[:, 0] += 0.25 * (hit * x_first * (over[..., 0] + 0.01) * sign[..., 0]).sum(1)
        p[:, 1] += 0.25 * (hit * ~x_first * (over[..., 1] + 0.01) * sign[..., 1]).sum(1)
        p = np.clip(p, [0.65, 0.6], [W - 0.65, H - 1.15])
    else:
        raise RuntimeError("nhãn còn chồng nhau")
    pos = dict(zip(nodes, p))
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes((0, 0, 1, 1))
    for u, v, rel in g.edges(data="rel"):
        ax.annotate("", pos[v], pos[u], zorder=1, arrowprops={
            "arrowstyle": "-|>", "color": REL_COLORS[rel], "lw": 1.1, "alpha": 0.65, "mutation_scale": 8,
            "shrinkA": radius[u] * 72, "shrinkB": radius[v] * 72, "connectionstyle": "arc3,rad=0.08"})
    for n, (x, y) in pos.items():
        ax.add_patch(plt.Circle((x, y), radius[n], fc=COLORS[n[0]], ec="white", lw=1.2, zorder=3))
        ax.text(x, y - radius[n] - 0.04, label[n], ha="center", va="top", fontsize=8.8, linespacing=1.05, zorder=4,
                fontweight="bold" if g.degree(n) >= 8 else "normal",
                path_effects=[patheffects.withStroke(linewidth=2.5, foreground="white")])
    count = Counter(n[0] for n in nodes)
    rels = Counter(rel for *_, rel in g.edges(data="rel"))
    first = ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=10, color=c, label=f"{k} ({count[k]})")
                               for k, c in COLORS.items()], ncol=6, loc="upper center", bbox_to_anchor=(0.5, 0.995),
                      frameon=False, fontsize=9.5, handletextpad=0.1, columnspacing=1.0)
    ax.add_artist(first)
    ax.legend(handles=[Line2D([], [], lw=2.5, color=c, label=f"{k} ({rels[k]})") for k, c in REL_COLORS.items()],
              ncol=4, loc="upper center", bbox_to_anchor=(0.5, 0.972), frameon=False, fontsize=9.5)
    ax.set(xlim=(0, W), ylim=(0, H))
    ax.axis("off")
    fig.savefig(OUT / "v4_kg.pdf")


def q_policy():
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, n in zip(axes, (1500, 20000)):
        q = DiabetesQLearningEngine()  # khởi tạo đã học 1.500 tập
        if n != 1500:
            q.q_table[:] = 0
            q._pretrain_clinical_policy(n)
        pol = q.q_table.argmax(axis=1).reshape(4, 6)
        ax.imshow(pol, cmap=ListedColormap(["#c7e9c0", "#fdd49e", "#fc8d59", "#d7301f"]), vmin=0, vmax=3, aspect="auto")
        for i in range(4):
            for j in range(6):
                ax.text(j, i, f"$a_{pol[i, j]}$", ha="center", va="center")
        ax.set_title(f"{n:,} tập mô phỏng".replace(",", "."))
        ax.set_xticks(range(6), [f"{b}\n{c}" for b in ("BMI < 23", "23–25", "≥ 25") for c in ("không", "có")], fontsize=8)
        ax.set_yticks(range(4), ["< 100", "100–125", "126–179", "≥ 180"])
        ax.set_xlabel("Phân tầng BMI / có bệnh đồng mắc")
        print(n, "a3 ở mức ≥ 180:", int((pol[3] == 3).sum()), "/ 6")
    axes[0].set_ylabel("Glucose lúc đói (mg/dL)")
    fig.tight_layout()
    fig.savefig(OUT / "v4_q_policy.pdf")


if __name__ == "__main__":
    q_policy()
    knowledge_graph()
    roc_pr()
