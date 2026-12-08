import numpy as np
import cvxpy as cp
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

assets = ["AAPL\n(Tech)", "XOM\n(Energy)", "JNJ\n(Health)", "JPM\n(Finance)"]
n = len(assets)

mu_hat = np.array([0.12, 0.08, 0.06, 0.09])

Sigma = np.array([
    [0.0400, 0.0060, 0.0020, 0.0080],
    [0.0060, 0.0225, 0.0015, 0.0050],
    [0.0020, 0.0015, 0.0100, 0.0030],
    [0.0080, 0.0050, 0.0030, 0.0196],
])

S_half = np.linalg.cholesky(Sigma)
r_star = 0.08
kappa = 0.10

w_std = cp.Variable(n)
objective_std = cp.Minimize(cp.quad_form(w_std, Sigma))
constraints_std = [
    mu_hat @ w_std >= r_star,
    cp.sum(w_std) == 1,
    w_std >= 0,
]
prob_std = cp.Problem(objective_std, constraints_std)
prob_std.solve(solver=cp.CLARABEL)

w_std_val = w_std.value
print("=== Standard MVO ===")
print(f"Status      : {prob_std.status}")
print(f"Portfolio variance: {prob_std.value:.6f}")
for a, wi in zip(assets, w_std_val):
    print(f"  {a.replace(chr(10),' '):<20}: {wi:.4f}")

w_rob = cp.Variable(n)
objective_rob = cp.Minimize(cp.quad_form(w_rob, Sigma))
constraints_rob = [
    mu_hat @ w_rob - kappa * cp.norm(S_half @ w_rob, 2) >= r_star,
    cp.sum(w_rob) == 1,
    w_rob >= 0,
]
prob_rob = cp.Problem(objective_rob, constraints_rob)
prob_rob.solve(solver=cp.CLARABEL)

w_rob_val = w_rob.value
print("\n=== Robust SOCP ===")
print(f"Status      : {prob_rob.status}")
print(f"Portfolio variance: {prob_rob.value:.6f}")
for a, wi in zip(assets, w_rob_val):
    print(f"  {a.replace(chr(10),' '):<20}: {wi:.4f}")

x = np.arange(n)
width = 0.35

fig, ax = plt.subplots(figsize=(9, 5.5), facecolor="#0D0D0D")
ax.set_facecolor("#0D0D0D")

bars1 = ax.bar(x - width/2, w_std_val, width,
               color="#00C2FF", linewidth=0, zorder=3, label="Standard MVO")
bars2 = ax.bar(x + width/2, w_rob_val, width,
               color="#FF6B35", linewidth=0, zorder=3, label="Robust SOCP")

for bar in bars1:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
            f"{bar.get_height():.3f}", ha="center", va="bottom",
            color="#00C2FF", fontsize=9, fontweight="bold", fontfamily="monospace")

for bar in bars2:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
            f"{bar.get_height():.3f}", ha="center", va="bottom",
            color="#FF6B35", fontsize=9, fontweight="bold", fontfamily="monospace")

ax.yaxis.grid(True, color="#2A2A2A", linewidth=0.8, zorder=0)
ax.set_axisbelow(True)
ax.spines[:].set_visible(False)
ax.tick_params(colors="#AAAAAA")

ax.set_xticks(x)
ax.set_xticklabels(assets, color="#CCCCCC", fontsize=10)
ax.set_ylabel("Portfolio Weight", color="#AAAAAA", fontsize=10)
ax.set_ylim(0, max(w_std_val.max(), w_rob_val.max()) * 1.22)

ax.set_title("Portfolio Weights: Standard MVO vs Robust SOCP",
             color="white", fontsize=13, fontweight="bold", pad=14)
fig.text(0.5, 0.91,
         f"κ = {kappa}  |  r* = {r_star}  |  4-asset universe",
         ha="center", color="#888888", fontsize=9, fontfamily="monospace")

patch1 = mpatches.Patch(color="#00C2FF", label="Standard MVO")
patch2 = mpatches.Patch(color="#FF6B35", label=f"Robust SOCP  (κ={kappa})")
ax.legend(handles=[patch1, patch2], loc="upper right",
          framealpha=0.15, edgecolor="#444444",
          labelcolor="white", fontsize=9)

plt.tight_layout(rect=[0, 0, 1, 0.92])
out_path = "/mnt/user-data/outputs/portfolio_weights.png"
plt.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.savefig("/mnt/user-data/outputs/portfolio_weights.pdf", bbox_inches="tight",
            facecolor=fig.get_facecolor())
print(f"\nChart saved → {out_path}")
