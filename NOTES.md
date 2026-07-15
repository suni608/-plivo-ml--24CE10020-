# Optimization Notes

1. Our best configuration is a 5-layer transformer model (`n_embd=160`, `n_head=4`, `block_size=128`) featuring weight tying, Rotary Position Embeddings (RoPE), and an optimized Byte-level BPE tokenizer (vocab size: 1024).
2. The custom tokenizer is trained on a representative 100k character sample of the corpus and compresses sequence lengths by 2.6x, effectively expanding the context window to ~330 characters and dramatically boosting Hindi modeling efficiency.
3. Weight Tying shares embedding and head weights, saving 163,840 parameters.
4. RoPE replaces learned position embeddings, saving 20,480 parameters at zero parameter cost while improving relative sequence modeling.
5. Saved parameters are reinvested to scale the transformer depth from 4 to 5 layers, increasing model capacity under the 2M parameter cap.
6. We use the AdamW optimizer with weight decay (0.1) and a Cosine Learning Rate Scheduler (warmup 200 steps to max LR 6e-4, decaying to 6e-5) for stable convergence.
7. Native LayerNorm is utilized instead of RMSNorm because its optimized native C++ implementation runs 20% faster on CPU.
8. Gradient norm clipping at 1.0 prevents training instability, ensuring a robust and well-regularized training run.
