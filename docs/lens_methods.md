# Lens methods

A lens turns internal model values into a readout. Each method makes different assumptions about how to interpret those values. A readout shows an association. Use [causal interventions](causal_interventions.md) to test whether changing a direction affects an answer.

## Terms and notation

- The **residual stream** is the running set of values that decoder blocks update.
- A **direction** is a vector in that space. An edit can remove or add a component along it.
- **Unembedding** maps a representation to scores for vocabulary tokens.
- `h_l` is the residual stream after block `l`. `U(x) = W_U norm(x)` is the model's normalization and unembedding. `d` is the size of the hidden representation.
- **Fitting** estimates a lens's parameters from example text. Keep evaluation prompts separate from fitting text.

## Logit Lens

- **Measures:** what the model would predict if the remaining blocks did nothing: `softmax(U(h_l))`.
- **Assumes:** middle layers use the same basis as the last one. This often fails in early layers.
- **Cost:** one unembedding per position. No fitting.
- **Differs:** it is the J-Lens with `J_l = I`.

## J-Lens

Published by Gurnee et al. (2026).

$$
J_l = \mathbb{E}_{\text{prompts},\; t,\; t' \ge t}\left[\frac{\partial h_{\text{target},t'}}{\partial h_{l,t}}\right]
$$

$$
\text{readout} = \mathrm{softmax}(U(J_l h_l))
$$

- **Measures:** tokens the activation makes the model more disposed to say, now or later, on average.
- **Assumes:** one averaged linear map describes the later layers.
- **Implementation:** as in the reference code, a one-hot cotangent is placed at every kept position, which gives a *sum*
  over targets and a mean over sources. The first 16 positions and the last are skipped. `target_layer=-2` selects the
  paper's penultimate-layer variant.
- **Checked:** against a brute-force Jacobian on nine architectures, and against the authors' estimator on a tiny Qwen3
  (identical).
- **Cost:** `d / rows_per_pass` backward passes per prompt; `d * d` floats per layer.
- **Limits:** single tokens only. The average can hide context-dependent effects.
- **CogniLens extension:** `mode="low_rank"` finds the row space with vector-Jacobian products and projects onto it with
  Jacobian-vector products. It is exact at full rank.

## R-Lens

Published by Blank and Bhatia (2026), using RelP. The J-Lens estimator runs on a graph where some factors are constants:

| Rule | Forward (unchanged) | Treated as constant |
| --- | --- | --- |
| LN | `g * x / rms(x)` | `1 / rms(x)` |
| Identity | `act(z) = z * gate(z)` | `gate(z)` |
| Half | `p = act * up` | half of `p` |

- **Measures:** the same as the J-Lens, with relevance coefficients in place of gradients.
- **Assumes:** normalisation scales and gates carry no content of their own. Attention keeps ordinary gradients.
- **Implementation:** each patched module is compared with its stock forward before use. Unknown norms, activations and
  mixture-of-experts blocks raise an error.
- **Checked:** identical to the authors' rules on a tiny Qwen3.
- **Cost:** the same as the J-Lens.
- **CogniLens extensions:** LayerNorm, plain `act(Wx)` MLPs (identity rule only) and Phi-3's fused MLP.

## J++ Lens

Published by Ayonrinde and Lindsey (2026).

$$
J_l = \sum_i w_{l,i}\, \mathbb{E}\left[\text{relevance Jacobian} \mid h_l \in \text{cluster } i\right]
$$

1. Normalise and centre activations, project them on 64 principal components, and cluster with k-means (8 clusters).
2. Average one relevance Jacobian per cluster. Clusters under 50 positions use the pooled map.
3. Learn signed weights that maximise recall@10 on labelled prompts, by Adam on a smooth surrogate from three starts.
4. When reading, leave out tokens with no letter or digit.

- **Measures:** the same as the R-Lens after down-weighting clusters with incoherent readouts.
- **Assumes:** the labelled prompts represent the prompts you will read.
- **Checked:** routing and experts are identical to the authors' code on a tiny model, and recall agrees at every tested
  weighting. Learned weights differ slightly, because the reference drops the norm's epsilon and rounding accumulates
  over the search.
- **Cost:** an R-Lens fit, `experts * d * d` floats per layer while fitting, and a weight search.
- **Limits:** weights are fitted on labels, so evaluate on different prompts. `fit_info` records the fitting recall,
  weights, cluster sizes and fallbacks. `pooled_jacobian(layer)` gives the matching unfiltered baseline.

## Template Lens

Published by Gurnee et al. (2026), appendix.

$$
t_w = (\Sigma + \lambda I)^{-1} (\mu_w - \mu)
$$

`mu_w` is the mean residual at the end of passages that phrase `w` would naturally continue.

- **Measures:** how much an activation resembles the moment before saying a phrase.
- **Assumes:** contexts isolate the phrase and activations are roughly Gaussian with shared covariance.
- **Cost:** one forward pass per context and one `d * d` solve per layer.
- **Limits:** the vocabulary is fixed in advance. The authors report that it can skip ahead to the answer and that some
  phrases rank high everywhere.
- **CogniLens choices:** the paper does not give `lambda`; the default is 1% of the mean variance. The bundled vocabulary
  has 27 phrases with 3 contexts each, against about 12,700 words in the paper. With fewer contexts than dimensions the
  covariance is rank deficient, which is logged and recorded. `score="cosine"` is an alternative to the paper's
  projection.

## Oracle Lens

Published by Gurnee et al. (2026), appendix. This implementation follows the text; no official code was used.

1. **Reconstructor:** a fine-tuned model copy maps a phrase to the whitened activation just before it (cosine loss).
2. **Dictionary:** corpus phrases of several lengths, mapped by the reconstructor.
3. **Teacher:** non-negative orthogonal matching pursuit over a random half of one length's phrases.
4. **Oracle:** a second model copy learns to write the teacher's list from an injected activation, then is refined by
   reinforcement learning on the variance its phrases explain.

Reading samples phrases, reconstructs them and refits non-negative coefficients.

- **Measures:** phrases whose reconstructed directions add up to part of the activation.
- **Assumes:** the reconstructor generalises to phrases it did not see.
- **Not specified in the paper, chosen here:** where the reconstructor's prediction is read (last block plus a linear
  map), where the activation enters the oracle (one input embedding), the prompt wording and the reinforcement-learning
  algorithm (REINFORCE).
- **`mode="lightweight"`** trains only the last blocks and skips reinforcement learning. It is an approximation.
  `mode="full"` runs every stage, but at default sizes is still far smaller than the paper's.
- **Cost:** two fp32 model copies and four training stages, for one layer.
- **Limits:** compare `held_out["explained_variance"]` with `held_out["shuffled_control"]`. If it is not higher, the
  readouts are not informative, and CogniLens warns.
