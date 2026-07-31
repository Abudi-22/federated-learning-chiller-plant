# Reproducibility and interpretation guide

## Fixed experimental design

- Global processing seed: 2026
- Simulated clients: 5
- Heterogeneity settings: low, medium and high
- Repeated seeds: 13, 37, 73, 101 and 2025
- Communication rounds: 25
- Local epochs per round: 1
- Client participation: 100%
- Batch size: 512
- Learning rate: 0.001
- Weight decay: 1e-6
- Final architecture: two-hidden-layer MLP with 16,777 trainable parameters

## Algorithm-specific qualification

FedProx was tuned over `mu = {0.0, 0.001, 0.01, 0.1, 0.5}` and validation selected `mu = 0.0`, which removes the proximal penalty and makes the final configuration mathematically equivalent to FedAvg. SCAFFOLD used the shared learning rate and round budget without a comparable algorithm-specific tuning grid.

Because the design used one local epoch and full participation, local client drift was restricted. These conditions may reduce the circumstances in which FedProx and SCAFFOLD are expected to provide an advantage. The comparison is controlled but not fully balanced.

## Deployment qualification

The reported predictive performance is moderate and class-level detection is uneven. The artefact is intended as a reproducible research framework and algorithm-screening baseline, not as a production maintenance system. Operational validation requires genuine multi-plant data, event-level evaluation, engineer review, privacy safeguards and a balanced tuning study.
