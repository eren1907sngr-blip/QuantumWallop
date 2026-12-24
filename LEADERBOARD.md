# QuantumWallop live leaderboard

Updated **2026-12-24 09:36:01 UTC** from commit `e4893a2`. Every model trains on the earlier transactions and is tested on the later ones. Ranked by known fraud caught when reviewing the riskiest 1%, then PR-AUC.

## Bitcoin transactions (Elliptic, 46,564 labelled)

13,969 test transactions, 879 known fraud. Top 1% = 140 alerts; the most any model can catch there is 140.

| Rank | Model | Fraud caught (top 1%) | Alerts that were fraud | Caught in top 5% | PR-AUC |
|---|---|---|---|---|---|
| 1 | Gradient boosting (classical) | 140 (15.9%) | 100% | 67.1% | 0.753 |
| 2 | **QuantumWallop QNN (4 qubits, ensemble of 5, quantum)** | 140 (15.9%) | 100% | 59.4% | 0.677 |
| 3 | XGBoost (classical) | 139 (15.8%) | 99% | 67.6% | 0.760 |
| 4 | **QuantumWallop QNN (4 qubits, quantum)** | 118 (13.4%) | 84% | 52.9% | 0.535 |
| 5 | Small neural network, 8 hidden (classical) | 86 (9.8%) | 61% | 60.9% | 0.548 |
| 6 | Logistic regression (classical) | 85 (9.7%) | 61% | 44.1% | 0.441 |

## Credit-card payments (European cardholders, 284,807)

85,442 test transactions, 108 known fraud. Top 1% = 854 alerts; the most any model can catch there is 108.

| Rank | Model | Fraud caught (top 1%) | Fraud amount caught (top 1%) | Alerts that were fraud | Caught in top 5% | PR-AUC |
|---|---|---|---|---|---|---|
| 1 | Gradient boosting (classical) | 95 (88.0%) | 89.8% | 11% | 89.8% | 0.797 |
| 2 | Logistic regression (classical) | 93 (86.1%) | 83.0% | 11% | 90.7% | 0.807 |
| 3 | XGBoost (classical) | 93 (86.1%) | 87.3% | 11% | 90.7% | 0.805 |
| 4 | Small neural network, 8 hidden (classical) | 93 (86.1%) | 83.0% | 11% | 90.7% | 0.759 |
| 5 | **QuantumWallop QNN (4 qubits, ensemble of 5, quantum)** | 93 (86.1%) | 82.9% | 11% | 88.9% | 0.680 |
| 6 | **QuantumWallop QNN (4 qubits, quantum)** | 91 (84.3%) | 82.7% | 11% | 89.8% | 0.747 |

## Synthetic sample (20,000 rows)

6,000 test transactions, 150 known fraud. Top 1% = 60 alerts; the most any model can catch there is 60.

| Rank | Model | Fraud caught (top 1%) | Alerts that were fraud | Caught in top 5% | PR-AUC |
|---|---|---|---|---|---|
| 1 | **QuantumWallop QNN (4 qubits, ensemble of 5, quantum)** | 59 (39.3%) | 98% | 83.3% | 0.817 |
| 2 | Small neural network, 8 hidden (classical) | 59 (39.3%) | 98% | 82.0% | 0.815 |
| 3 | Gradient boosting (classical) | 59 (39.3%) | 98% | 81.3% | 0.812 |
| 4 | XGBoost (classical) | 59 (39.3%) | 98% | 80.7% | 0.808 |
| 5 | **QuantumWallop QNN (4 qubits, quantum)** | 59 (39.3%) | 98% | 81.3% | 0.803 |
| 6 | Logistic regression (classical) | 59 (39.3%) | 98% | 78.0% | 0.745 |

<sub>Research demo, not financial advice. Quantum models in bold.</sub>
