# Two banks, one fraud model, no pooled data

Banks rarely may share transactions, yet each sees only part of the fraud. In federated training every bank trains on
its own rows and sends only model weights to a server, which averages them. This example does that for the
QuantumWallop hybrid model with [NVIDIA FLARE](https://github.com/NVIDIA/NVFlare), simulated on one machine.

```bash
pip install -r requirements.txt "nvflare[PT]>=2.9"
python examples/federated-banks/job.py                                       # synthetic data, offline
python examples/federated-banks/job.py --source elliptic --split temporal    # real Bitcoin transactions
```

Any `config.yaml` key works as a flag, plus `--small_bank_share` (default 0.2). Results go to
`outputs/federated/results.json`.

## Measured on Elliptic Bitcoin data

20,000 labelled transactions: 80% at the large bank, 20% at the small one. Trained on time steps 1-34, tested on
35-49, 4 qubits, 5 rounds, seeds 0-9. Mean ± standard deviation of test PR-AUC (higher is better), and the mean share
of all fraud found in the riskiest 1%:

| Trained on | Large bank PR-AUC | top 1% | Small bank PR-AUC | top 1% |
|---|---|---|---|---|
| its own rows only | 0.449 ± 0.171 | 9.0% | 0.361 ± 0.100 | 7.5% |
| **federated** | 0.420 ± 0.128 | 10.2% | 0.451 ± 0.131 | 11.2% |
| all rows pooled | 0.453 ± 0.144 | 9.4% | 0.442 ± 0.142 | 8.6% |
| its own rows, gradient boosting | 0.801 ± 0.015 | 15.3% | 0.780 ± 0.050 | 15.7% |

- The small bank scored higher with the shared model in 8 of 10 runs. Runs differ a lot, so read this as a sign, not proof.
- The large bank gained nothing in PR-AUC (better in 3 of 10 runs).
- Gradient boosting on one bank's own rows is far ahead of every quantum version here. This example shows how banks
  could train together, not that the quantum model is the best one to train.

## What leaves a bank

Model weights, the number of training steps and one validation score per round. Rows, labels and scaling statistics
stay. Weights can still leak information about training data: this example adds no encryption and no differential
privacy, which a real deployment needs to consider. In the simulation both banks are cut from one public dataset; in
`client.py`, replace `load_banks(...)` with the bank's own table.

Research example, not financial advice.
