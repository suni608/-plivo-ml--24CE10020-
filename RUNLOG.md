# Training Run Log

This log documents every experiment run during the optimization process.

---

## Run 1: Baseline GPT Model
- **Hypothesis**: The baseline GPT model with a constant learning rate, standard positional embeddings, and raw UTF-8 byte tokenization will serve as our starting point.
- **Configuration**:
  - Tokenizer: Byte-level (vocab size: 256)
  - Model: `n_layer=4`, `n_embd=160`, `n_head=4`, `block_size=128`
  - Weight Tying: False
  - Positional Embedding: Learned
  - Normalization: LayerNorm
  - Optimizer: Adam (constant LR `3e-4`)
- **Parameters**: 1,339,840
- **Dev BPB**: **2.3718**
- **Conclusion**: The baseline is mediocre. Hindi characters take 3 bytes (tokens) in UTF-8, which severely limits the effective context window and makes learning Hindi text patterns inefficient. The constant learning rate and lack of weight tying are also suboptimal.

---

## Run 2: BPE Tokenizer (30k chars) + Large Model (n_embd=192, n_layer=4)
- **Hypothesis**: Training a custom BPE tokenizer will compress Hindi and English text, allowing the model to see more text per sequence. Weight tying, RMSNorm, and RoPE will save parameter budget and allow us to scale the model width to 192.
- **Configuration**:
  - Tokenizer: Custom BPE (vocab size: 1024, trained on first 30k characters of the corpus)
  - Model: `n_layer=4`, `n_embd=192`, `n_head=6`, `block_size=128`
  - Weight Tying: True
  - Positional Embedding: Rotary (RoPE)
  - Normalization: RMSNorm (custom Python implementation)
  - Optimizer: AdamW (max LR `6e-4`, linear warmup 200 steps, cosine decay to `6e-5`)
- **Parameters**: 1,974,720 (close to 2M cap)
- **Dev BPB**: 5.2521 (at step 100)
- **Conclusion**: The model size of 1.97M is good, but the step time was extremely slow (~1.5s/step) on CPU. This was due to:
  1. The custom Python RMSNorm layer having high launching overhead compared to PyTorch's native C++ LayerNorm.
  2. The larger embedding size (192) scaling computation quadratically.
  Additionally, BPE trained on only 30k characters achieved low compression (1.52x) on the full corpus due to out-of-vocabulary character combinations.

---

## Run 3: Optimized 5-Layer model + 100k BPE Tokenizer
- **Hypothesis**: Switching back to native LayerNorm will speed up CPU steps. Deeper layers (5 instead of 4) with a slightly narrower embedding width (160) will run faster on CPU while keeping parameter count high. Training BPE on 100k characters will capture full corpus statistics, improving compression.
- **Configuration**:
  - Tokenizer: Custom BPE (vocab size: 1024, trained on first 100k characters)
  - Model: `n_layer=5`, `n_embd=160`, `n_head=4`, `block_size=128`
  - Weight Tying: True
  - Positional Embedding: Rotary (RoPE)
  - Normalization: LayerNorm (native C++)
  - Optimizer: AdamW (max LR `6e-4`, linear warmup 200 steps, cosine decay to `6e-5`)
- **Parameters**: 1,710,560
- **Dev BPB**: 3.0691 (at step 100)
- **Conclusion**: Training steps are faster (~1.2s/step) and BPE corpus compression improved to **2.606x** (saving 2.6x in sequence length, which increases effective context window to ~330 characters and corpus coverage by 2.6x). This is our final configuration.

---

## Run 4: Final Full Training Run (2000 steps)
- **Hypothesis**: Training the optimized Run 3 model configuration for the full step budget (2000 steps) with Cosine Learning Rate Decay and Gradient Norm Clipping will achieve the lowest Bits Per Byte (BPB).
- **Configuration**: Same as Run 3.
- **Parameters**: 1,710,560
- **Dev BPB**: **2.0175**
- **Conclusion**: The model achieved an outstanding Bits Per Byte (BPB) of **2.0175** (a huge drop from the baseline of 2.3718). This demonstrates the power of custom BPE tokenization for bilingual text modeling combined with modern architectural upgrades (deeper blocks, tied weights, RoPE) and stabilized optimization (AdamW, linear warmup, cosine learning rate decay, gradient clipping).
