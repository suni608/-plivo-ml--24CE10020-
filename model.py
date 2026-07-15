import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class Config:
    vocab_size = 1024      # BPE vocab size (default 1024)
    block_size = 128
    n_layer = 5
    n_head = 4
    n_embd = 160
    dropout = 0.0
    tie_weights = True     # Tie embedding and head weights
    rope = True           # Use Rotary Position Embeddings
    rmsnorm = False        # Use LayerNorm (faster on CPU)
    scaled_residual_init = False  # GPT-2 style: shrink residual-branch outputs by 1/sqrt(2*n_layer)

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        variance = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(variance + self.eps) * self.weight

def rotate_half(x):
    x1 = x[..., :x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb(q, k, cos, sin):
    # q, k shape: (B, n_head, T, head_dim)
    # cos, sin shape: (1, 1, T, head_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed

class RoPE(nn.Module):
    def __init__(self, head_dim, max_seq_len=256, theta=10000.0):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos", emb.cos()[None, None, :, :])
        self.register_buffer("sin", emb.sin()[None, None, :, :])

    def forward(self, q, k):
        T = q.shape[2]
        cos = self.cos[:, :, :T, :]
        sin = self.sin[:, :, :T, :]
        return apply_rotary_pos_emb(q, k, cos, sin)

class SelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.proj.RESIDUAL_OUT = True
        self.drop = nn.Dropout(cfg.dropout)
        self.rope = RoPE(cfg.n_embd // cfg.n_head, cfg.block_size) if cfg.rope else None

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, n_head, T, head_dim)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        
        if self.rope is not None:
            q, k = self.rope(q, k)
            
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.drop(self.proj(y))

class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        norm_layer = RMSNorm if cfg.rmsnorm else nn.LayerNorm
        self.ln1 = norm_layer(cfg.n_embd)
        self.attn = SelfAttention(cfg)
        self.ln2 = norm_layer(cfg.n_embd)
        mlp_out = nn.Linear(4 * cfg.n_embd, cfg.n_embd)
        mlp_out.RESIDUAL_OUT = True
        self.mlp = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd), nn.GELU(),
            mlp_out, nn.Dropout(cfg.dropout))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x

class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = None if cfg.rope else nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = RMSNorm(cfg.n_embd) if cfg.rmsnorm else nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.tie_weights:
            self.head.weight = self.tok_emb.weight
        self.apply(self._init)
        if cfg.scaled_residual_init:
            scale = 1.0 / math.sqrt(2 * cfg.n_layer)
            for m in self.modules():
                if getattr(m, "RESIDUAL_OUT", False):
                    nn.init.normal_(m.weight, mean=0.0, std=0.02 * scale)

    def _init(self, m):
        if isinstance(m, nn.Linear):
            # Scale weights of residual projection layers
            std = 0.02
            nn.init.normal_(m.weight, mean=0.0, std=std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.tok_emb(idx)
        if self.pos_emb is not None:
            pos = torch.arange(T, device=idx.device)
            x = x + self.pos_emb(pos)[None, :, :]
        x = self.drop(x)
        for blk in self.blocks:
            x = blk(x)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)),
                                   targets.reshape(-1))
        return logits, loss

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
