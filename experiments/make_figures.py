"""Figures from results/*.json -> docs/figures/*.png."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
F = ROOT / "docs" / "figures"
F.mkdir(parents=True, exist_ok=True)
paper = json.loads((R / "paper.json").read_text())

# 1. paired risks
fig, ax = plt.subplots(figsize=(6.4, 4.0))
for key, ls, lab in (("paired_grid_textbox_intercept", "-", "intercept from Textbox 1"), ("paired_grid_rate_intercept", ":", "intercept matched to 7.7%")):
    rows = [r for r in paper[key] if r["no_toothpaste"] == 0]
    for grade, col in ((0, "#1f6f8b"), (1, "#c0392b")):
        g = [r for r in rows if r["grade12"] == grade]
        x = [r["d3mft5"] for r in g]
        name = "sound" if grade == 0 else "grade 1-2"
        ax.plot(x, [r["risk_treatment"] for r in g], ls, color=col, lw=2, label=f"varnish, {name} ({lab})" if ls == "-" else None)
        ax.plot(x, [r["risk_reference"] for r in g], ls, color=col, lw=1, alpha=0.6, label=f"sealant, {name} ({lab})" if ls == "-" else None)
ax.set_xlabel("d3mft at age 5 years")
ax.set_ylabel("36-month risk of occlusal dentin caries")
ax.set_title("Same tooth, two methods (rebuilt published model)\nsolid: Textbox intercept, dotted: rate-matched intercept", fontsize=9)
ax.legend(fontsize=7, loc="upper left")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(F / "paired_risk.png", dpi=150)

# 2. decision curve
fig, ax = plt.subplots(figsize=(6.4, 4.0))
nb = paper["decision_textbox_intercept"]["net_benefit"]
t = [r["threshold"] for r in nb]
ax.plot(t, [r["all_sealant"] for r in nb], "-o", color="#1f6f8b", ms=3, label="seal all (expected)")
ax.plot(t, [r["model_guided"] for r in nb], "-o", color="#c0392b", ms=3, label="seal if predicted benefit > t (expected)")
ax.axhline(0, color="k", lw=1, label="varnish all")
ax.set_ylim(-0.03, 0.05)
ax.set_title("Expected net benefit of sealing instead of varnish (rebuilt model, Textbox intercept)", fontsize=8)
ax.set_xlabel("threshold t: smallest prevented 36-month risk worth a sealant")
ax.set_ylabel("net benefit (lesions prevented per tooth)")
ax.legend(fontsize=7)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(F / "decision_curve.png", dpi=150)

# 3. simulation
sim = json.loads((R / "sim.json").read_text())
fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
ax = axes[0]
labels, pos = [], 0
for name, sc in sim["scenarios"].items():
    for k, col in (("apparent_auroc", "#7f8c8d"), ("external_auroc", "#1f6f8b")):
        q = sc["nonempty_" + k]
        ax.errorbar(pos, q["0.5"], yerr=[[q["0.5"] - q["0.025"]], [q["0.975"] - q["0.5"]]], fmt="o", color=col, capsize=3)
        labels.append(("apparent" if k.startswith("app") else "new data") + "\n" + name.replace("sigma_u=", "sd u="))
        pos += 1
    ax.hlines(sc["fixed_part_external_auroc"], pos - 2.3, pos - 0.7, color="#c0392b", lw=0.9, ls=":")
ax.axhline(0.69, color="k", lw=0.8, ls="--")
ax.set_xticks(range(pos))
ax.set_xticklabels(labels, fontsize=8.5)
ax.set_ylabel("AUROC (median, 95% range)")
ax.set_title("Lasso + refit, 330 children (synthetic, non-empty selections)\ndashed: reported 0.69; dotted: covariate part of the true model", fontsize=8)
ax = axes[1]
sc = sim["scenarios"]["sigma_u=0.0"]
fr = sc["selection_frequency"]
names = list(fr)
LABELS = {"age": "age", "boy": "sex (boy)", "d3mft5": "d3mft at age 5", "plaque": "plaque", "grade12": "caries grade 1-2", "upper_jaw": "upper jaw",
          "brush_lt2": "brushing < 2/day", "suppl_lt_daily": "F supplements < daily", "no_toothpaste": "F toothpaste not usually",
          "parents_help_lt_daily": "parents help < daily", "sugar_more": "sugar more often", "county_ostfold": "county Østfold",
          "county_oppland": "county Oppland", "same_clinician": "same clinician", "varnish": "varnish (vs sealant)"}
ax.barh(range(len(names)), [fr[n] for n in names], color=["#c0392b" if n in ("d3mft5", "grade12", "varnish", "no_toothpaste") else "#95a5a6" for n in names])
ax.set_yticks(range(len(names)))
ax.set_yticklabels([LABELS[n] for n in names], fontsize=9)
ax.set_xlabel("selection frequency (sd u = 0)")
ax.set_title("red: the 4 true predictors", fontsize=8)
fig.tight_layout()
fig.savefig(F / "simulation.png", dpi=150)
print("figures written")
