# Lab 3 Discussion Guide

Short answers to the questions most likely to come up, in the order of the notebook.

## Data and tokenization

**Why add `<bos>` and `<eos>` yourself with `add_special_tokens=False`?**
Some tokenizers add special tokens automatically and some don't. Adding them by hand guarantees exactly one `<bos>` and one `<eos>`, whichever tokenizer is used.

**Why must `<pad>` have its own id?**
The loss uses `ignore_index=pad`. If pad shared an id with `<eos>`, the model would never be trained to produce `<eos>` and would never learn to stop.

**Why remove long training pairs instead of truncating them?**
A truncated target still ends in `<eos>`, so the model would learn to stop in the middle of a sentence. Validation and test sentences are never removed: their sources are truncated so that every sentence still gets a translation.

**Why are BLEU references decoded from the token ids instead of using the raw text?**
Hypotheses and references then pass through the same tokenizer normalization and detokenization. BLEU only measures translation quality, not formatting differences.

**Why not just `tokenizer.decode`?**
The provided `tokenizer.json` has no decoder, so `decode` returns the raw pieces with the Metaspace marker: `'▁i ▁m ▁not ▁mis er able ▁.'`. BLEU on that would count subword pieces, not words. `detokenize` joins the pieces and turns `▁` back into spaces. The notebook checks that this gives back all 486 raw test references exactly.

**Why normalize the input in `translate`?**
The dataset is lowercase, without accents or apostrophes, with spaces around `. ! ?` (`je ne suis pas aux pieces .`). The tokenizer has no normalizer, so `Je`, `é`, `à`, `'` would all become `<unk>`. `normalize_french` lowercases, strips accents (NFKD), turns any other character into a space and splits off punctuation. The test data is already in this form, so BLEU is unaffected.

**What can the model translate?**
Only sentences like the training data: short *I am / you are / he is / we are …* sentences. A question like *Où est la gare ?* is out of domain. For the live test, use sentences such as *Je suis fatigué.*, *Elle est plus grande que moi.*, *Il n'est pas là.*

**About the `@@` in some training sentences:** about 13.6% of the French training sentences contain leftover subword-nmt markers (`fr@@ u@@ it@@ s`). Validation and test have none. The provided tokenizer even has these pieces in its vocabulary, so we kept the provided data unchanged. Cleaning it (`"@@ " → ""`) would be a reasonable improvement.

**What is teacher forcing?**
During training the decoder input is the *true* previous token (`tgt[:, :-1]`), and the label is the next token (`tgt[:, 1:]`). All positions are trained in parallel (Transformer) or without feeding back the model's own errors (LSTM).

## Part 1: Transformer

**Embedding:** `token_embedding(ids) + position_embedding(0..n-1)`. Both are learned `nn.Embedding`s. The positional table has `max_len` rows, so the model cannot handle sequences longer than 32. There is no dropout here, as the handout requires.

**Why divide the scores by √d_k?**
The dot product of two random d_k-dimensional vectors has variance ∝ d_k. Large scores saturate the softmax (almost one-hot), which makes its gradients tiny. Dividing by √d_k keeps the scores at unit scale.

**How are multiple heads computed without a loop?**
Project to `d`, then reshape `(B, n, d) → (B, n, h, d_k) → transpose → (B, h, n, d_k)`. The matrix multiply `q @ kᵀ` then runs for all heads at once. `merge_heads` undoes the reshape, and `out_proj` mixes the heads.

**The three masks:**
| Attention | Mask |
|---|---|
| encoder self | source padding |
| decoder self | target padding AND lower-triangular (causal) |
| cross | source padding (keys come from the encoder) |

**Why mask with the minimum float instead of `-inf`?**
`exp(min − max) = 0`, so the result is identical. A row in which every key is masked would give NaN with `-inf` (0/0), while the minimum float gives a uniform row. It cannot happen here (position 0 is `<bos>`), but it is the safer choice.

**Post-norm vs pre-norm:** we use post-norm, `LayerNorm(x + Dropout(sublayer(x)))`, exactly as in the paper and the diagram. Pre-norm trains more stably for very deep models, which a 3-layer model does not need.

**Weight tying:** `output_projection.weight = decoder.embedding.token_embedding.weight`. The logit of word *w* is `hidden · embedding(w)`, so words that are used similarly also get similar input vectors. It saves `d × V` parameters and regularizes. Only the decoder side is tied, because the encoder uses a different (French) vocabulary. `model.parameters()` returns the shared tensor once, so the parameter count is correct.

**Why initialize the embeddings with std = 1/√d?**
Because of the tying, the first logits are dot products of a LayerNorm output (norm ≈ √d) with embedding rows. A std of 1/√d keeps those logits around 1, which gives a stable start.

**Sanity checks to show live:** changing a future target token leaves the earlier logits unchanged (causal mask works). Adding source padding changes nothing (padding mask works). Attention rows sum to 1 and padded keys get weight 0.

## Training, checkpoints and decoding

- Adam, lr 1e-3, gradient clipping at 1.0, cross-entropy ignoring pad, averaged per real token.
- `_best.pt` is saved when the validation loss improves; `_last.pt` is saved every epoch and is used to resume. A checkpoint stores the config, so `load_checkpoint` can rebuild the model without any other code state.
- The data order is seeded with `SEED + epoch`, so every model sees identical batches and resuming keeps the same order.
- **Greedy:** take the argmax at each step. Fast, but cannot undo an early mistake.
- **Beam search:** keep the k best prefixes by summed log-probability, and take the top 2k candidates so that k beams stay alive when some finish. Hypotheses ending in `<eos>` go to the finished list. Pick the best by `score / length^α` (α = 0.6). Without length normalization, short outputs win, because every extra token adds a negative log-probability.
- **Stopping rule:** stop when no alive beam can still beat the best finished hypothesis. A beam's log-probability only decreases, so its best possible normalized score is `score / (MAX_LEN-1)^α`. The naive rule "stop once k hypotheses have finished" is wrong: weak beams that end early can fill those k slots while the best beam is still running. I hit exactly this bug while testing, where beam search with k = 3 scored *below* greedy decoding, and fixed it with this bound.
- `reorder_state` makes the decoder state follow the beams that survive. For the LSTM this matters (h and c differ per beam). For the Transformer the encoder memory is the same for every beam, but the same interface is used.
- Verified: beam search with k = 1 gives exactly the same output as greedy decoding.

## Part 2: Linear attention

**Formula:** `out_i = φ(q_i)ᵀ S / (φ(q_i)ᵀ z)` with `S = Σ_j φ(k_j) v_jᵀ` and `z = Σ_j φ(k_j)`, where `φ(x) = ELU(x) + 1 > 0`.

**Why is it linear?** `(φ(Q) φ(K)ᵀ) V = φ(Q) (φ(K)ᵀ V)` by associativity. The right-hand side never builds the n × n matrix: the cost is O(n·d_k²) instead of O(n²·d_k).

**Why ELU + 1?** The similarities must be positive (like `exp`), so that the normalized weights form a proper weighted average. ELU + 1 is positive, smooth, and has a non-zero gradient everywhere, unlike ReLU, which has zero gradient for negative inputs.

**Padding mask:** set φ(k_j) = 0 for padded keys, so they add nothing to S or z.

**Causal mask:** use prefix sums `S_i = Σ_{j≤i}`, `z_i = Σ_{j≤i}` with `cumsum`. The full sums would let position i see future target tokens.

**Parameter count:** identical to Part 1. Only the way Q, K and V are combined changes.

**Why is it not faster here?** n ≤ 32 and d_k = 8 to 32, so n² d_k ≈ n d_k². The causal version stores a d_k × d_k matrix for every position. The FFNs and the vocabulary projection dominate the cost anyway. The benchmark shows the gap opening as n grows into the hundreds and thousands.

**Why is the quality usually lower?** The softmax can produce sharp, almost one-hot weights, which is what word alignment needs. ELU + 1 produces smoother weights, and the attention matrix has rank ≤ d_k. The heatmaps show this.

**The attention matrix in the plots:** computed only when `need_weights=True`, as `φ(Q)φ(K)ᵀ` normalized per row. It was checked to give exactly the same output as the fast path.

## Part 3: Bi-LSTM + additive attention

**Why pack the padded sequence?** Without packing, the backward LSTM starts reading at the padding tokens, so its final state (which initializes the decoder) would depend on the amount of padding in the batch.

**Decoder initialization:** `h0 = tanh(W_h [h_fwd; h_bwd])`, `c0 = W_c [c_fwd; c_bwd]`, done per layer. `h_n` has shape `(2L, B, h)`, ordered as layer0-fwd, layer0-bwd, …, so `view(L, 2, B, h)` separates the layers and the directions.

**Additive attention:** `e_j = vᵀ tanh(W1 h̄_j + W2 s_{t-1})`, mask the padding, softmax, then `context = Σ α_j h̄_j`. `W1 h̄_j` is computed once per sentence. Bahdanau attention uses the *previous* decoder state as the query, because the context is an input of the current step.

**Decoder step:** LSTM input is `[E(y_{t-1}); context]`. Output: `tanh(W_o [s_t; context; E(y_{t-1})])`, then the vocabulary layer. The intermediate layer keeps the output matrix at d × V instead of (3h + d) × V.

**Why apply dropout by hand?** `nn.LSTM(dropout=…)` only acts between stacked layers, so with 1 layer it does nothing (PyTorch even warns about this). Dropout is applied to the embeddings and before the output layer.

**Why is the LSTM slower to train than the Transformer?** The decoder is a Python loop over time steps, because each step needs the previous hidden state. The Transformer decoder processes all target positions in one parallel pass.

## Experiments (justification)

- Selection uses **validation BLEU** (greedy). The test split is used only for the final numbers.
- Every run changes one factor at a time and is otherwise identical: seed, data order, optimizer, learning rate, epochs.
- Transformer: width (32 → 64 → 128), then the number of heads at fixed width (same parameter count).
- LSTM: depth (1 vs 2 layers), size (h = 256 vs 512), dropout (0.1 vs 0.3).
- Use the loss curves: train and validation decreasing together means underfitting (more capacity helps). Validation rising while train falls means overfitting (more dropout or fewer epochs).

## Live test

Run the setup cells and the class cells. The experiment cells then only reload the finished checkpoints (nothing is retrained). Then run the demo cell and call `translate(model, "your sentence")`. Each checkpoint contains its config, so `load_checkpoint(path)` rebuilds the exact model.
