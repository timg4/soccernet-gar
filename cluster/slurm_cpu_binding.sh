#!/usr/bin/env bash
# Execution-only repair. Explicit srun choice overrides stale/default CPU masks.
# The frozen R01 scripts are sourced unchanged by separate wrappers.
srun() {
    command srun --cpu-bind=cores "$@"
}
