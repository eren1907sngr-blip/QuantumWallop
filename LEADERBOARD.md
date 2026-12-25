# QuantumWallop live leaderboard

Updated **2026-12-25 09:39:46 UTC** from commit `4202694`. Every model trains on the earlier transactions and is tested on the later ones. Ranked by known fraud caught when reviewing the riskiest 1%, then PR-AUC.

## Bitcoin transactions (Elliptic, 46,564 labelled)

13,969 test transactions, 879 known fraud. Top 1% = 140 alerts; the most any model can catch there is 140.

| Rank | Model | Fraud caught (top 1%) | Alerts that were fraud | Caught in top 5% | PR-AUC |
|---|---|---|---|---|---|
| 1 | Gradient boosting (classical) | 140 (15.9%) | 100% | 67.1% | 0.753 |
| 2 | **Combined (quantum + gradient boosting)** | 140 (15.9%) | 100% | 66.2% | 0.741 |
| 3 | **QuantumWallop QNN (4 qubits, ensemble of 5, quantum)** | 140 (15.9%) | 100% | 59.2% | 0.677 |
| 4 | XGBoost (classical) | 139 (15.8%) | 99% | 67.6% | 0.760 |
| 5 | **QuantumWallop QNN (4 qubits, quantum)** | 116 (13.2%) | 83% | 51.9% | 0.525 |
| 6 | Small neural network, 8 hidden (classical) | 86 (9.8%) | 61% | 60.9% | 0.548 |
| 7 | Logistic regression (classical) | 85 (9.7%) | 61% | 44.1% | 0.441 |

## Credit-card payments (European cardholders, 284,807)

85,442 test transactions, 108 known fraud. Top 1% = 854 alerts; the most any model can catch there is 108.

| Rank | Model | Fraud caught (top 1%) | Fraud amount caught (top 1%) | Alerts that were fraud | Caught in top 5% | PR-AUC |
|---|---|---|---|---|---|---|
| 1 | **Combined (quantum + gradient boosting)** | 96 (88.9%) | 89.9% | 11% | 89.8% | 0.713 |
| 2 | Gradient boosting (classical) | 95 (88.0%) | 89.8% | 11% | 89.8% | 0.797 |
| 3 | Logistic regression (classical) | 93 (86.1%) | 83.0% | 11% | 90.7% | 0.807 |
| 4 | XGBoost (classical) | 93 (86.1%) | 87.3% | 11% | 90.7% | 0.805 |
| 5 | Small neural network, 8 hidden (classical) | 93 (86.1%) | 83.0% | 11% | 90.7% | 0.759 |
| 6 | **QuantumWallop QNN (4 qubits, ensemble of 5, quantum)** | 93 (86.1%) | 82.9% | 11% | 88.9% | 0.667 |
| 7 | **QuantumWallop QNN (4 qubits, quantum)** | 91 (84.3%) | 82.7% | 11% | 89.8% | 0.747 |

## Synthetic sample (20,000 rows)

6,000 test transactions, 150 known fraud. Top 1% = 60 alerts; the most any model can catch there is 60.

| Rank | Model | Fraud caught (top 1%) | Alerts that were fraud | Caught in top 5% | PR-AUC |
|---|---|---|---|---|---|
| 1 | **Combined (quantum + gradient boosting)** | 59 (39.3%) | 98% | 82.7% | 0.824 |
| 2 | **QuantumWallop QNN (4 qubits, ensemble of 5, quantum)** | 59 (39.3%) | 98% | 83.3% | 0.817 |
| 3 | Small neural network, 8 hidden (classical) | 59 (39.3%) | 98% | 82.0% | 0.815 |
| 4 | Gradient boosting (classical) | 59 (39.3%) | 98% | 81.3% | 0.812 |
| 5 | XGBoost (classical) | 59 (39.3%) | 98% | 80.7% | 0.808 |
| 6 | **QuantumWallop QNN (4 qubits, quantum)** | 59 (39.3%) | 98% | 81.3% | 0.803 |
| 7 | Logistic regression (classical) | 59 (39.3%) | 98% | 78.0% | 0.745 |

<sub>Research demo, not financial advice. Models with a quantum part in bold.</sub>
