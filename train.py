import argparse
import math
import time
import torch

from model import GPT, Config, RMSNorm
import tokenizer as tokenizer_mod

MAX_STEPS = 2000
MAX_PARAMS = 2_000_000

def get_batch(ids, block, batch, device):
    ix = torch.randint(len(ids) - block - 1, (batch,))
    x = torch.stack([ids[i:i + block] for i in ix])
    y = torch.stack([ids[i + 1:i + 1 + block] for i in ix])
    return x.to(device), y.to(device)

def get_lr(step, total_steps, max_lr, warmup_steps):
    if step < warmup_steps:
        # Linear warmup
        return max_lr * (step + 1) / warmup_steps
    # Cosine annealing decay
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    min_lr = 0.1 * max_lr
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out", default="ckpt.pt")
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--clip_grad", type=float, default=1.0)
    args = ap.parse_args()
    
    assert args.steps <= MAX_STEPS, f"cap: max {MAX_STEPS} steps"
    torch.manual_seed(args.seed)
    device = "cpu"

    text = open(args.data, encoding="utf-8").read()
    tok = tokenizer_mod.load()
    ids = torch.tensor(tok.encode(text), dtype=torch.long)
    print(f"corpus: {len(text.encode('utf-8')):,} bytes -> {len(ids):,} tokens "
          f"(vocab {tok.vocab_size})")

    cfg = Config()
    cfg.vocab_size = tok.vocab_size
    # We can override block_size or other Config elements dynamically if needed,
    # but let's stick to the cfg defaults unless explicitly wanted.
    
    model = GPT(cfg).to(device)
    n = model.n_params()
    print(f"model: {n:,} params")
    assert n <= MAX_PARAMS, f"cap: max {MAX_PARAMS:,} params"

    # Optimizer choices: AdamW with weight decay
    # We separate decayable (2D weights) and non-decayable parameters (1D biases/norms)
    decay = []
    no_decay = []
    for pn, p in model.named_parameters():
        if pn.endswith("bias") or p.ndim < 2:
            no_decay.append(p)
        else:
            decay.append(p)
            
    optim_groups = [
        {"params": decay, "weight_decay": args.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    
    opt = torch.optim.AdamW(optim_groups, lr=args.lr, betas=(0.9, 0.95))

    model.train()
    t0 = time.time()
    losses = []
    
    for step in range(1, args.steps + 1):
        # Set learning rate for this step
        lr = get_lr(step - 1, args.steps, args.lr, args.warmup)
        for param_group in opt.param_groups:
            param_group['lr'] = lr
            
        x, y = get_batch(ids, cfg.block_size, args.batch, device)
        _, loss = model(x, y)
        
        opt.zero_grad(set_to_none=True)
        loss.backward()
        
        # Gradient clipping
        if args.clip_grad > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
            
        opt.step()
        losses.append(loss.item())
        
        if step % args.log_every == 0 or step == 1:
            avg = sum(losses[-args.log_every:]) / len(losses[-args.log_every:])
            print(f"step {step:5d}  loss {avg:.4f}  lr {lr:.6f}  "
                  f"({(time.time()-t0)/step*1000:.0f} ms/step)")

    # Save model and config
    torch.save({"model": model.state_dict(),
                "config": {k: getattr(cfg, k) for k in dir(cfg)
                           if not k.startswith("_")
                           and not callable(getattr(cfg, k))},
               "steps": args.steps,
               "train_loss_curve": losses}, args.out)
    print(f"saved {args.out}  ({time.time()-t0:.0f}s total)")

if __name__ == "__main__":
    main()
