# Tracking pipeline

The deployed method is a fixed ensemble of two separately trained GINs. SUM and MEAN refer to neighbor aggregation, not spatial pooling or temporal pooling. Each model has 180,510 parameters.

## Inputs and features

Each clip contains 16 sampled tracking timepoints, typically about 300 ms apart. At each timepoint, 23 slots hold the ball, up to 11 home players, and up to 11 away players. Players are sorted by jersey number within each team. A changing player list can change slot identities, so a slot is not a guaranteed identity track.

The feature reader uses `videoTimeMs`, `frameNum`, `period`, `balls`, `homePlayers`, and `awayPlayers`. Event metadata is excluded from model inputs. The model uses tracking rather than video pixels.

Each object has eight features:

```python
[x, y, is_ball, is_home, is_away, dx, dy, z]
```

| Channel | Construction |
| --- | --- |
| x | Source x coordinate in meters, divided by 85 |
| y | Source y coordinate in meters, divided by 50 |
| is_ball | Ball indicator |
| is_home | Home-player indicator |
| is_away | Away-player indicator |
| dx | Difference from the preceding sampled x coordinate, divided by 110 |
| dy | Difference from the preceding sampled y coordinate, divided by 110 |
| z | Ball height divided by 30; player slots use a sentinel |

The constants 85 and 50 are configured scaling factors, not verified physical pitch half-dimensions. Displacements are computed slotwise when both consecutive slots are observed. They are not divided by elapsed time and are therefore not velocities in m/s. Observed objects without an observed predecessor retain zero deltas. A slot identity change can produce a spurious displacement.

For example, a ball at x=17 m, y=−10 m, z=1.5 m, with displacement dx=1.1 m and dy=−0.55 m, becomes:

```python
[0.2, -0.2, 1, 0, 0, 0.01, -0.005, 0.05]
```

This is a calculation example, not a measured clip.

### Missing values

The original parser uses −200 for missing values. After normalization, an absent object's spatial channels are −2, while its three type channels remain −200. For an observed player, the unused z channel starts at −200 and is divided by 30, producing about −6.667. Spatial mean pooling includes all 23 slots, including absent slots.

These are preserved baseline behaviors. There is no uniform separate missing-value mask in this path. Changing them requires a separate controlled comparison.

Visibility flags such as VISIBLE and ESTIMATED are not among the eight deployed input features. Neither are opponent distance, contact, possession, pass outcome, or acceleration. Tactical `positionGroup` affects the graph edges rather than adding a role one-hot feature. Jersey numbers order the slots and are not numerical predictors.

### Augmentation

The original training transformations independently mirror x together with dx, mirror y together with dy, and swap home/away indicators, each with probability 0.5. Displacement signs must follow the corresponding coordinate reflection.

## Graph construction

Each timepoint is a separate spatial graph. There are no temporal GNN edges. The same encoder weights process every graph.

The original positional graph contains bidirectional edges:

- between the ball and every observed player;
- between GK and DEF within a team;
- among DEF players and between DEF and MID;
- among MID players and between MID and FWD;
- among FWD players.

Missing roles leave the corresponding tactical edges absent. A ball edge can still exist. The baseline has no direct opponent-player edges and no distance or contact edge attributes.

For a batch of 32 clips:

```python
x.shape          == (11776, 8)   # 32 * 16 * 23
edge_index.shape == (2, E)       # total directed edges
batch.shape      == (11776,)    # node-to-timepoint-graph assignment
```

## Graph encoder

A linear layer projects each input from 8 to 64 dimensions. Twenty GIN layers then exchange messages. The core update is:

```text
message = SUM or MEAN of neighbor vectors
content = MLP((1 + epsilon) * own vector + message)
```

Epsilon is learned per layer. Each GIN MLP has two 64→64 linear layers with BatchNorm and ReLU. The surrounding DeepGCN `res+` blocks add LayerNorm, ReLU, dropout, and residual connections; the expression above describes the message-passing core rather than the whole block.

SUM also reflects how many neighbors contribute, while MEAN normalizes their contribution by neighbor count. Switching the reducer preserves the self term, MLPs, and graph. The two ensemble components are trained separately.

Both encoders then use `global_mean_pool` over the 23 nodes at each timepoint:

```text
(B * 16 * 23, 64) → (B * 16, 64) → (B, 16, 64)
```

After this readout, individual player representations are no longer available separately.

## Temporal pooling and classification

A learned position encoding of shape `(1,16,64)` is added to the per-timepoint vectors. Max pooling is then applied over time, independently for each feature channel:

```python
clip_features = (
    frame_features + learned_time_position
).max(dim=1).values
# (B, 16, 64) -> (B, 64)
```

Different channels can select different timepoints. This does not select a single most important frame. The baseline has no temporal convolution, LSTM, or self-attention in this step. Displacement features and positional encodings provide temporal information, but they do not form an explicit learned before/after interaction module.

The classification head is:

```text
Dropout(0.1) → Linear(64,64) → ReLU → Dropout(0.05) → Linear(64,10)
```

Softmax converts the logits to ten class probabilities. The confidence values have not been established as calibrated probabilities of correctness.

## Fixed ensemble

Full probability vectors are aligned by semantic class name and averaged in Float64:

```python
p_final = 0.5 * p_sum + 0.5 * p_mean
prediction = p_final.argmax()
```

The method averages probabilities before choosing a class. It does not average class IDs, logits, or winning confidences. Exact final ties follow alphabetical class order. Individual checkpoint replays retain the component's original class priority, even when stored vectors use a different column order.

## Training and evaluation

The E01 recipe uses cross-entropy, Adam with initial learning rate 0.001, at most 100 epochs, and gradient clipping at 1.0. Class-balanced sampling draws 4,000 examples per class per epoch, with no additional loss weighting. Repetition of rare examples does not create independent observations.

The learning-rate scheduler monitors validation loss, while checkpoint selection maximizes balanced accuracy. The native trainer can restore weights when reducing the learning rate, so validated snapshots must be tied to the epoch actually selected by that trainer. Own-history prediction replays are checked before using a checkpoint.

Balanced accuracy is the mean recall over all ten classes. Development evaluation uses three outer folds, each with 24 training games, six inner-selection games, and 15 assessment games. Outer predictions together cover 62,159 unique clips from 45 games. These are known development games after repeated experimentation.

The final pair instead trains on all 45 TRAIN games and uses the nine known official VALID games for selection. Its selected epochs are SUM 65 and MEAN 37. The pair is fixed before blind TEST inference. The known selection split is not a fresh holdout.

## Tested extensions and diagnostics

The G09 experiment added local ball/team pooling and a temporal residual branch with 2,272 parameters. It did not improve the controlled comparison and was not adopted. The D11 diagnostic computes proximity and control-transition proxies directly from source coordinates; these are neither possession annotations nor deployed G04 input features. See [Results](RESULTS.md).
