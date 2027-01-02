# QuantumWallop live leaderboard

Updated **2027-01-02 13:50:46 UTC** from commit `d5316f6`. Every model trains on the earlier transactions and is tested on the later ones. Ranked by known fraud caught when reviewing the riskiest 1%, then PR-AUC.

## Bitcoin transactions (Elliptic, 46,564 labelled)

13,969 test transactions, 879 known fraud. Top 1% = 140 alerts; the most any model can catch there is 140.

| Rank | Model | Fraud caught (top 1%) | Alerts that were fraud | Caught in top 5% | PR-AUC |
|---|---|---|---|---|---|
| 1 | Gradient boosting (classical) | 140 (15.9%) | 100% | 67.1% | 0.751 |
| 2 | Random forest (classical) | 140 (15.9%) | 100% | 67.7% | 0.749 |
| 3 | **Combined (quantum + boosting + forest)** | 140 (15.9%) | 100% | 67.5% | 0.747 |
| 4 | **QuantumWallop QNN (4 qubits, ensemble of 5, quantum)** | 140 (15.9%) | 100% | 59.6% | 0.678 |
| 5 | XGBoost (classical) | 139 (15.8%) | 99% | 67.6% | 0.760 |
| 6 | **QuantumWallop QNN (4 qubits, quantum)** | 115 (13.1%) | 82% | 52.0% | 0.526 |
| 7 | Small neural network, 8 hidden (classical) | 86 (9.8%) | 61% | 60.9% | 0.548 |
| 8 | Logistic regression (classical) | 85 (9.7%) | 61% | 44.1% | 0.441 |

## Credit-card payments (European cardholders, 284,807)

85,442 test transactions, 108 known fraud. Top 1% = 854 alerts; the most any model can catch there is 108.

| Rank | Model | Fraud caught (top 1%) | Fraud amount caught (top 1%) | Alerts that were fraud | Caught in top 5% | PR-AUC |
|---|---|---|---|---|---|---|
| 1 | Gradient boosting (classical) | 96 (88.9%) | 89.9% | 11% | 90.7% | 0.792 |
| 2 | **Combined (quantum + boosting + forest)** | 95 (88.0%) | 85.5% | 11% | 90.7% | 0.795 |
| 3 | Random forest (classical) | 93 (86.1%) | 83.1% | 11% | 90.7% | 0.819 |
| 4 | Logistic regression (classical) | 93 (86.1%) | 83.0% | 11% | 90.7% | 0.807 |
| 5 | XGBoost (classical) | 93 (86.1%) | 87.3% | 11% | 90.7% | 0.805 |
| 6 | Small neural network, 8 hidden (classical) | 93 (86.1%) | 83.0% | 11% | 90.7% | 0.759 |
| 7 | **QuantumWallop QNN (4 qubits, ensemble of 5, quantum)** | 92 (85.2%) | 82.8% | 11% | 88.9% | 0.675 |
| 8 | **QuantumWallop QNN (4 qubits, quantum)** | 91 (84.3%) | 82.7% | 11% | 89.8% | 0.747 |

## Synthetic sample (20,000 rows)

6,000 test transactions, 150 known fraud. Top 1% = 60 alerts; the most any model can catch there is 60.

| Rank | Model | Fraud caught (top 1%) | Alerts that were fraud | Caught in top 5% | PR-AUC |
|---|---|---|---|---|---|
| 1 | **Combined (quantum + boosting + forest)** | 60 (40.0%) | 100% | 82.0% | 0.827 |
| 2 | Small neural network, 8 hidden (classical) | 60 (40.0%) | 100% | 82.0% | 0.825 |
| 3 | Gradient boosting (classical) | 60 (40.0%) | 100% | 82.0% | 0.819 |
| 4 | Random forest (classical) | 59 (39.3%) | 98% | 82.0% | 0.821 |
| 5 | **QuantumWallop QNN (4 qubits, ensemble of 5, quantum)** | 59 (39.3%) | 98% | 82.7% | 0.815 |
| 6 | XGBoost (classical) | 59 (39.3%) | 98% | 81.3% | 0.806 |
| 7 | **QuantumWallop QNN (4 qubits, quantum)** | 59 (39.3%) | 98% | 80.7% | 0.779 |
| 8 | Logistic regression (classical) | 59 (39.3%) | 98% | 78.7% | 0.740 |

<sub>Research demo, not financial advice. Models with a quantum part in bold.</sub>
