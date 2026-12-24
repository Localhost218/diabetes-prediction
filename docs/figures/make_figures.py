"""Vẽ Hình 7.1, 7.2, 8.1 của báo cáo v4 từ mô hình, đồ thị Neo4j và Q-table hiện tại (cần Neo4j đang chạy).

Chạy từ thư mục gốc: .venv/bin/python docs/figures/make_figures.py
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import joblib
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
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
        rows = [(r["h"], r["hl"], r["t"], r["tl"]) for r in s.run(
            "MATCH (h)-[r]->(t) RETURN h.name AS h, labels(h)[0] AS hl, t.name AS t, labels(t)[0] AS tl")]
    g = nx.MultiDiGraph()
    g.add_edges_from(((hl, h), (tl, t)) for h, hl, t, tl in rows)  # khóa (loại, tên): có tên trùng ở hai loại
    assert (len(g), g.number_of_edges()) == (69, 104), (len(g), g.number_of_edges())  # số ghi trong báo cáo
    # mỗi loại thực thể một cột: đọc được tên của cả 69 nút
    cols = [["RiskFactor"], ["Disease", "Intervention"], ["Test", "Complication"], ["Drug"]]
    pos = {}
    for x, labels in enumerate(cols):
        names = [n for lb in labels for n in sorted(g) if n[0] == lb]
        for i, n in enumerate(names):
            pos[n] = (x * 3.4, -(i + 0.5) * 24 / len(names))
    fig, ax = plt.subplots(figsize=(13, 12))
    nx.draw_networkx_edges(g, pos, ax=ax, edge_color="#999999", width=0.6, alpha=0.55, arrowsize=7, node_size=90)
    nx.draw_networkx_nodes(g, pos, ax=ax, node_size=90, node_color=[COLORS[n[0]] for n in g])
    for n, (x, y) in pos.items():
        ax.text(x + 0.09, y + 0.16, n[1], fontsize=9, bbox={"fc": "white", "ec": "none", "alpha": 0.75, "pad": 0.4})
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=c, label=k) for k, c in COLORS.items()],
              ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=10)
    ax.set_xlim(-0.3, 13)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "v4_kg.pdf", bbox_inches="tight")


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
