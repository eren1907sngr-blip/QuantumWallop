# Examples

## `cudaq_fraud_qnn.py`: hybrid QNN for fraud detection in pure CUDA-Q + PyTorch

A self-contained version of the QuantumWallop model (no PennyLane, no downloads):
linear encoder → `tanh·π/2` → RY angle embedding → RZ-RY-RZ layers + CNOT ring → ⟨Z⟩ → linear head.
Gradients use the parameter-shift rule, and all shifted circuits of a mini-batch go to
`cudaq.observe` in one broadcast call with a list of `spin.z(i)` observables.

```bash
pip install cudaq torch scikit-learn
python examples/cudaq_fraud_qnn.py                    # nvidia GPU target, falls back to qpp-cpu
python examples/cudaq_fraud_qnn.py --target qpp-cpu   # about 2.5 minutes on a laptop CPU
```

Sample run (qpp-cpu, defaults: 4 qubits, 2 layers, 5 epochs, 2,000 synthetic transactions, ~3.5% fraud):

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Hybrid QNN (CUDA-Q, 4 qubits) | 0.865 | 0.602 |
| Logistic regression | 0.875 | 0.618 |

`tests/test_forward.py::test_cudaq_example_gradients` checks the parameter-shift gradients against
finite differences. Research example, not financial advice.

## `assistant-ui-mascot/`: React chat with the animated mascot

A chat built on [assistant-ui](https://github.com/assistant-ui/assistant-ui) with the QuantumWallop mascot. See its
[README](assistant-ui-mascot/README.md).
