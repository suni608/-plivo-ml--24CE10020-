"""Optimized trainer with AdamW, Cosine LR scheduler, warmup, weight decay, and gradient clipping.
"""
import argparse
import time
import math
import sys
import torch

from model import GPT, Config
import tokenizer as tokenizer_mod
from evaluate import bits_per_byte

MAX_STEPS = 2000
MAX_PARAMS = 2_000_000


def get_batch(ids, block, batch, device):
    ix = torch.randint(len(ids) - block - 1, (batch,))
    x = torch.stack([ids[i:i + block] for i in ix])
    y = torch.stack([ids[i + 1:i + 1 + block] for i in ix])
    return x.to(device), y.to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=6e-4) # Higher LR for AdamW + warmup + cosine decay
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out", default="ckpt.pt")
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--warmup_steps", type=int, default=200)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--tokenizer_path", default=None,
                     help="override tokenizer.json for experimentation only")
    ap.add_argument("--dev_file", default=None,
                     help="optional dev file to monitor bpb during training (not an optimizer step)")
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--n_layer", type=int, default=None)
    ap.add_argument("--n_embd", type=int, default=None)
    ap.add_argument("--n_head", type=int, default=None)
    ap.add_argument("--block_size", type=int, default=None)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--scaled_residual_init", action="store_true")
    args = ap.parse_args()
    assert args.steps <= MAX_STEPS, f"cap: max {MAX_STEPS} steps"
    torch.manual_seed(args.seed)
    device = "cpu"

    text = open(args.data, encoding="utf-8").read()
    tok = tokenizer_mod.load(args.tokenizer_path)
    
    # Fast BPE encoding happens here
    print("Encoding training text...", flush=True)
    t_enc_start = time.time()
    ids = torch.tensor(tok.encode(text), dtype=torch.long)
    print(f"Encoded in {time.time()-t_enc_start:.2f}s", flush=True)
    print(f"corpus: {len(text.encode('utf-8')):,} bytes -> {len(ids):,} tokens "
          f"(vocab {tok.vocab_size})", flush=True)

    cfg = Config()
    cfg.vocab_size = tok.vocab_size
    if args.n_layer is not None:
        cfg.n_layer = args.n_layer
    if args.n_embd is not None:
        cfg.n_embd = args.n_embd
    if args.n_head is not None:
        cfg.n_head = args.n_head
    if args.block_size is not None:
        cfg.block_size = args.block_size
    cfg.scaled_residual_init = args.scaled_residual_init
    model = GPT(cfg).to(device)
    n = model.n_params()
    print(f"model: {n:,} params", flush=True)
    assert n <= MAX_PARAMS, f"cap: max {MAX_PARAMS:,} params"

    # Separate parameters for weight decay: apply to 2D parameters (weights), exclude 1D (biases, norms)
    decay_params = []
    nodecay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.dim() >= 2:
            decay_params.append(param)
        else:
            nodecay_params.append(param)
    
    optim_groups = [
        {"params": decay_params, "weight_decay": args.weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0}
    ]
    opt = torch.optim.AdamW(optim_groups, lr=args.lr, betas=(0.9, 0.95), eps=1e-8)

    dev_text = open(args.dev_file, encoding="utf-8").read() if args.dev_file else None

    model.train()
    t0 = time.time()
    losses = []
    
    warmup_steps = args.warmup_steps
    max_lr = args.lr
    min_lr = max_lr * 0.1  # decay to 10% of max learning rate

    print("Starting training loop...", flush=True)
    for step in range(1, args.steps + 1):
        # Cosine LR scheduler with linear warmup
        if step < warmup_steps:
            lr = max_lr * (step / warmup_steps)
        elif step > args.steps:
            lr = min_lr
        else:
            decay_ratio = (step - warmup_steps) / (args.steps - warmup_steps)
            coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
            lr = min_lr + coeff * (max_lr - min_lr)
            
        for param_group in opt.param_groups:
            param_group['lr'] = lr
            
        opt.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(args.grad_accum):
            x, y = get_batch(ids, cfg.block_size, args.batch, device)
            _, loss = model(x, y)
            (loss / args.grad_accum).backward()
            accum_loss += loss.item() / args.grad_accum

        # Gradient norm clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        opt.step()
        losses.append(accum_loss)

        if step % args.log_every == 0 or step == 1:
            avg = sum(losses[-args.log_every:]) / len(losses[-args.log_every:])
            print(f"step {step:5d}  loss {avg:.4f}  lr {lr:.2e}  "
                  f"({(time.time()-t0)/step*1000:.0f} ms/step)", flush=True)

        if dev_text is not None and (step % args.eval_every == 0 or step == args.steps):
            model.eval()
            bpb, _, _ = bits_per_byte(model, cfg, tok, dev_text)
            model.train()
            print(f"  [dev] step {step:5d}  bpb {bpb:.4f}", flush=True)

    # Save checkpoint
    torch.save({"model": model.state_dict(),
                "config": {k: getattr(cfg, k) for k in dir(cfg)
                           if not k.startswith("_")
                           and not callable(getattr(cfg, k))},
                "steps": args.steps,
                "train_loss_curve": losses}, args.out)
    print(f"saved {args.out}  ({time.time()-t0:.0f}s total)", flush=True)


if __name__ == "__main__":
    main()
