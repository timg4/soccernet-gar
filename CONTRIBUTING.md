# Contributing

Each change should test a specific hypothesis. Before a training comparison, define the inputs, control model, game splits, changed component, parameter count, resource budget, and success criteria. Changing graph edges, features, and temporal pooling at once makes the result difficult to attribute.

For feature changes, describe the formula, units, scaling, missing values, and tensor shapes. The original eight channels and their sentinel behavior are documented in [Architecture](docs/ARCHITECTURE.md). Cleaning up missing-value handling is a separate intervention, not an incidental fix to the control.

Before interpreting a result, check:

- identical input IDs and disjoint games for training, selection, and assessment;
- the correct model factory and SUM/MEAN operators when loading weights;
- semantic class order and complete probability vectors;
- source and checkpoint hashes, plus reproduction of the selected historical predictions;
- balanced accuracy, support, recall, precision, and F1 for all ten classes;
- individual folds and game-level uncertainty alongside pooled metrics.

Historical source archives bind exact file bytes. `.gitattributes` therefore disables automatic line-ending normalization for scientific sources. Save new Slurm scripts with LF endings. Do not resolve a replay failure by relaxing its predeclared tolerance.

```bash
python -m pytest
python -m compileall -q gar_models scripts tests
```

These data-free checks have a limited scope; a new model also needs appropriate integration and GPU checks. Do not commit datasets, videos, checkpoints, tokens, or personal cluster configurations. Use game-disjoint TRAIN data for new experiments. Leaderboard feedback must not drive post-hoc threshold or ensemble-weight searches.
