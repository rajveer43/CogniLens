# Causal interventions

`CausalIntervention.run` applies edits to the residual stream and reports the answer's log-probability, whether the top
token is right, the KL divergence from the baseline, and the size of the edit. Results are marked `evidence="causal"`.

| Edit | Effect |
| --- | --- |
| `ablate(directions)` | removes the whole span of the directions, through an orthonormal basis |
| `patch(source)` | replaces the residual with another prompt's |
| `patch(source, directions)` | replaces only its component in those directions |
| `inject(direction, strength)` | adds a direction, scaled to the residual's norm |

| Control | Question it answers |
| --- | --- |
| `random_ablation` | does removing any direction do this? |
| `norm_matched` | does any change of the same size do this? This is the main comparison |
| ablating the control concept's direction | is the effect specific to this concept? |
| `sham` | does the hook itself change anything? It must not |

For position and layer controls, repeat the edit with other `positions` or another layer key.

**Restoration** ablates a direction at one layer and writes its clean value back at a later one. Only that direction is
restored: replacing the full residual everywhere would recover the output by construction. The recovery ratio is
`(restored - ablated) / (baseline - ablated)`, and `None` when the ablation did less than 0.05 nats of damage.

**Patching** needs prompts of equal token length. Others are skipped, and each result reports its `n`.
