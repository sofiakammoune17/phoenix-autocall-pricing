import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# WORST-OF PHOENIX AUTOCALL - MONTE CARLO PRICING
# ============================================================

np.random.seed(42)

# -----------------------------
# 1. Paramètres de marché
# -----------------------------
assets = ["Tesla", "Apple", "BNP Paribas"]

S0 = np.array([100, 100, 100], dtype=float)

vols = np.array([0.45, 0.25, 0.30])      # volatilités annuelles
dividends = np.array([0.00, 0.005, 0.06]) # dividendes continus
r = 0.03                                  # taux sans risque

corr_matrix = np.array([
    [1.00, 0.45, 0.30],
    [0.45, 1.00, 0.35],
    [0.30, 0.35, 1.00]
])

# -----------------------------
# 2. Paramètres produit
# -----------------------------
nominal = 100
T = 5
steps_per_year = 252
n_simulations = 20000

coupon = 0.10                     # coupon annuel 10%
autocall_barrier = 1.00            # rappel si worst-of >= 100%
coupon_barrier = 0.70              # coupon si worst-of >= 70%
protection_barrier = 0.60          # capital protégé si worst-of >= 60%
non_call_years = 1                 # pas de rappel possible avant année 1

total_steps = T * steps_per_year
dt = 1 / steps_per_year

# Cholesky pour générer des chocs corrélés
chol = np.linalg.cholesky(corr_matrix)

# -----------------------------
# 3. Fonction de pricing
# -----------------------------
def price_phoenix_autocall(
    S0,
    vols,
    dividends,
    r,
    corr_matrix,
    coupon,
    autocall_barrier,
    coupon_barrier,
    protection_barrier,
    T,
    steps_per_year,
    n_simulations,
    non_call_years=1,
    return_paths=False
):
    n_assets = len(S0)
    total_steps = T * steps_per_year
    dt = 1 / steps_per_year
    chol = np.linalg.cholesky(corr_matrix)

    payoffs = []
    call_years = []
    coupon_memory_list = []
    worst_final_list = []
    sample_paths = []

    for i in range(n_simulations):
        S = S0.copy()
        memory_coupons = 0
        called = False

        path_worst = [1.0]

        for t in range(1, total_steps + 1):
            z = np.random.normal(size=n_assets)
            correlated_z = chol @ z

            S = S * np.exp(
                (r - dividends - 0.5 * vols**2) * dt
                + vols * np.sqrt(dt) * correlated_z
            )

            worst_perf = np.min(S / S0)
            path_worst.append(worst_perf)

            # Observation annuelle
            if t % steps_per_year == 0:
                year = t // steps_per_year

                # Coupon Phoenix avec mémoire
                if worst_perf >= coupon_barrier:
                    memory_coupons += coupon

                # Autocall après période non-call
                if year > non_call_years and worst_perf >= autocall_barrier:
                    payoff = nominal * (1 + memory_coupons)
                    payoffs.append(payoff)
                    call_years.append(year)
                    coupon_memory_list.append(memory_coupons)
                    worst_final_list.append(worst_perf)
                    called = True
                    break

        # Si pas rappelé avant maturité
        if not called:
            final_worst = np.min(S / S0)

            if final_worst >= protection_barrier:
                payoff = nominal * (1 + memory_coupons)
            else:
                payoff = nominal * final_worst + nominal * memory_coupons

            payoffs.append(payoff)
            call_years.append(T)
            coupon_memory_list.append(memory_coupons)
            worst_final_list.append(final_worst)

        if return_paths and i < 80:
            sample_paths.append(path_worst)

    payoffs = np.array(payoffs)
    call_years = np.array(call_years)
    coupon_memory_list = np.array(coupon_memory_list)
    worst_final_list = np.array(worst_final_list)

    price = np.exp(-r * T) * np.mean(payoffs)

    results = {
        "price": price,
        "payoffs": payoffs,
        "call_years": call_years,
        "coupon_memory": coupon_memory_list,
        "worst_final": worst_final_list,
        "sample_paths": sample_paths
    }

    return results


# -----------------------------
# 4. Pricing principal
# -----------------------------
results = price_phoenix_autocall(
    S0=S0,
    vols=vols,
    dividends=dividends,
    r=r,
    corr_matrix=corr_matrix,
    coupon=coupon,
    autocall_barrier=autocall_barrier,
    coupon_barrier=coupon_barrier,
    protection_barrier=protection_barrier,
    T=T,
    steps_per_year=steps_per_year,
    n_simulations=n_simulations,
    non_call_years=non_call_years,
    return_paths=True
)

price = results["price"]
payoffs = results["payoffs"]
call_years = results["call_years"]
worst_final = results["worst_final"]
sample_paths = results["sample_paths"]

# -----------------------------
# 5. Résultats
# -----------------------------
print("\n==============================")
print("WORST-OF PHOENIX AUTOCALL")
print("==============================")
print(f"Prix estimé : {price:.2f}")
print(f"Payoff moyen non actualisé : {np.mean(payoffs):.2f}")
print(f"Payoff minimum : {np.min(payoffs):.2f}")
print(f"Payoff maximum : {np.max(payoffs):.2f}")
print(f"Probabilité de perte en capital : {np.mean(worst_final < protection_barrier) * 100:.2f}%")
print(f"Probabilité d'autocall : {np.mean(call_years < T) * 100:.2f}%")
print("==============================\n")

# Probabilités de rappel par année
call_table = pd.DataFrame({
    "Année": range(1, T + 1),
    "Probabilité de remboursement (%)": [
        np.mean(call_years == year) * 100 for year in range(1, T + 1)
    ]
})

print("Probabilités de remboursement par année :")
print(call_table.to_string(index=False))

# -----------------------------
# 6. Graphique 1 : trajectoires worst-of
# -----------------------------
plt.figure(figsize=(12, 6))

for path in sample_paths:
    time_axis = np.linspace(0, len(path) / steps_per_year, len(path))
    plt.plot(time_axis, path, alpha=0.45)

plt.axhline(autocall_barrier, linestyle="--", label="Barrière Autocall 100%")
plt.axhline(coupon_barrier, linestyle="--", label="Barrière Coupon 70%")
plt.axhline(protection_barrier, linestyle="--", label="Barrière Protection 60%")

plt.title("Trajectoires simulées du Worst-Of")
plt.xlabel("Temps en années")
plt.ylabel("Worst-Of Performance")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("worst_of_paths.png", dpi=300)
plt.show()

# -----------------------------
# 7. Graphique 2 : distribution des payoffs
# -----------------------------
plt.figure(figsize=(10, 6))

plt.hist(payoffs, bins=40, edgecolor="black")

plt.title("Distribution des payoffs du Phoenix Autocall")
plt.xlabel("Payoff")
plt.ylabel("Fréquence")
plt.grid(True)
plt.tight_layout()
plt.savefig("payoff_distribution_phoenix.png", dpi=300)
plt.show()

# -----------------------------
# 8. Graphique 3 : probabilité de rappel
# -----------------------------
plt.figure(figsize=(10, 6))

plt.bar(call_table["Année"], call_table["Probabilité de remboursement (%)"], edgecolor="black")

plt.title("Probabilité de remboursement anticipé par année")
plt.xlabel("Année")
plt.ylabel("Probabilité (%)")
plt.xticks(range(1, T + 1))
plt.grid(True)
plt.tight_layout()
plt.savefig("autocall_probabilities.png", dpi=300)
plt.show()

# ============================================================
# 9. Stress tests
# ============================================================

def stress_test():
    scenarios = []

    # Base case
    scenarios.append(("Base case", vols, corr_matrix, r))

    # Volatilité +10 points
    scenarios.append(("Vol +10 pts", vols + 0.10, corr_matrix, r))

    # Volatilité -10 points
    scenarios.append(("Vol -10 pts", np.maximum(vols - 0.10, 0.01), corr_matrix, r))

    # Corrélation élevée
    high_corr = np.array([
        [1.00, 0.80, 0.80],
        [0.80, 1.00, 0.80],
        [0.80, 0.80, 1.00]
    ])
    scenarios.append(("Corrélation élevée", vols, high_corr, r))

    # Corrélation faible
    low_corr = np.array([
        [1.00, 0.10, 0.10],
        [0.10, 1.00, 0.10],
        [0.10, 0.10, 1.00]
    ])
    scenarios.append(("Corrélation faible", vols, low_corr, r))

    # Taux +1%
    scenarios.append(("Taux +1%", vols, corr_matrix, r + 0.01))

    rows = []

    for name, v, c, rate in scenarios:
        res = price_phoenix_autocall(
            S0=S0,
            vols=v,
            dividends=dividends,
            r=rate,
            corr_matrix=c,
            coupon=coupon,
            autocall_barrier=autocall_barrier,
            coupon_barrier=coupon_barrier,
            protection_barrier=protection_barrier,
            T=T,
            steps_per_year=steps_per_year,
            n_simulations=8000,
            non_call_years=non_call_years,
            return_paths=False
        )

        rows.append({
            "Scénario": name,
            "Prix estimé": round(res["price"], 2),
            "Payoff moyen": round(np.mean(res["payoffs"]), 2),
            "Prob. autocall (%)": round(np.mean(res["call_years"] < T) * 100, 2),
            "Prob. perte capital (%)": round(np.mean(res["worst_final"] < protection_barrier) * 100, 2)
        })

    return pd.DataFrame(rows)


stress_results = stress_test()

print("\nStress tests :")
print(stress_results.to_string(index=False))

# Sauvegarde Excel
stress_results.to_excel("stress_tests_phoenix_autocall.xlsx", index=False)

print("\nFichiers sauvegardés :")
print("- worst_of_paths.png")
print("- payoff_distribution_phoenix.png")
print("- autocall_probabilities.png")
print("- stress_tests_phoenix_autocall.xlsx")