# Results

| Lambda | Test Accuracy | Sparsity |
|--------|--------------|----------|
| 0.001  | 36.7%        | Learned during training |

## Why L1 Encourages Sparsity
L1 penalty increases loss when many gates remain active. To reduce total loss, the model pushes unnecessary gate values toward zero, effectively pruning weak connections.