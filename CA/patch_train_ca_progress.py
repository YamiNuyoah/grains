from pathlib import Path

p = Path(r"D:\code\grain_web\CA\ca_surrogate\train_ca_morph_surrogate.py")
s = p.read_text(encoding="utf-8")

bak = p.with_suffix(".py.bak_progress")
bak.write_text(s, encoding="utf-8")

# 1. 给 argparse 增加 print-every 参数
old = '    ap.add_argument("--eval-every", type=int, default=5)\n'
new = '''    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--print-every", type=int, default=20, help="每多少个 batch 打印一次训练进度")
'''
if old in s and "--print-every" not in s:
    s = s.replace(old, new)

# 2. 修改 train_one_epoch 函数签名
old = "def train_one_epoch(model, loader, opt, scaler, device, amp: bool, lambda_dice: float, lambda_frac: float):"
new = "def train_one_epoch(model, loader, opt, scaler, device, amp: bool, lambda_dice: float, lambda_frac: float, epoch: int = 0, print_every: int = 20):"
if old in s:
    s = s.replace(old, new)

# 3. 给 train loop 加 batch 进度
old = '''    for b in loader:
        x = b["x"].to(device, non_blocking=True)
'''
new = '''    total_batches = len(loader)
    for step, b in enumerate(loader, 1):
        x = b["x"].to(device, non_blocking=True)
'''
if old in s:
    s = s.replace(old, new, 1)

old = '''        total += float(loss.detach().cpu()) * x.size(0)
        n += x.size(0)
    return total / max(1, n)
'''
new = '''        total += float(loss.detach().cpu()) * x.size(0)
        n += x.size(0)

        if print_every > 0 and (step == 1 or step % print_every == 0 or step == total_batches):
            print(
                f"[TRAIN] epoch={epoch:04d} batch={step}/{total_batches} "
                f"loss_avg={total / max(1, n):.6f}",
                flush=True,
            )

    return total / max(1, n)
'''
if old in s:
    s = s.replace(old, new, 1)

# 4. 给 evaluate loop 加简单进度
old = '''    for b in loader:
        x = b["x"].to(device, non_blocking=True)
'''
new = '''    total_batches = len(loader)
    for step, b in enumerate(loader, 1):
        if step == 1 or step == total_batches or step % 50 == 0:
            print(f"[EVAL] batch={step}/{total_batches}", flush=True)
        x = b["x"].to(device, non_blocking=True)
'''
# 注意：这里替换第二个 for b in loader，也就是 evaluate 里的
if old in s:
    s = s.replace(old, new, 1)

# 5. 修改 main 里的调用
old = "        loss = train_one_epoch(model, train_loader, opt, scaler, device, args.amp, args.lambda_dice, args.lambda_frac)"
new = "        loss = train_one_epoch(model, train_loader, opt, scaler, device, args.amp, args.lambda_dice, args.lambda_frac, epoch=ep, print_every=args.print_every)"
if old in s:
    s = s.replace(old, new)

p.write_text(s, encoding="utf-8")
print("[OK] patched:", p)
print("[BAK]", bak)