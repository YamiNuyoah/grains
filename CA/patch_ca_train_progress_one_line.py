#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
patch_ca_train_progress_one_line.py

作用：
  修改 D:\code\grain_web\CA\ca_surrogate\train_ca_morph_surrogate_cached.py 的显示逻辑：

  1. 每个 epoch 训练阶段只占一行，使用 \r 持续刷新。
  2. 每个 epoch 的 eval 阶段也只占一行，使用 \r 持续刷新。
  3. 每个 epoch 结束后都打印 train / val 的 iou、dice、frac_mae 等指标。
  4. 默认每个 epoch 都评价。
  5. 是否保存 best weights 仍然单独提示，但不影响每个 epoch 的指标显示。

运行：
  conda activate grains
  cd D:\code\grain_web\CA
  python .\patch_ca_train_progress_one_line.py
"""

from pathlib import Path
import re

p = Path(r"D:\code\grain_web\CA\ca_surrogate\train_ca_morph_surrogate_cached.py")
if not p.exists():
    raise FileNotFoundError(p)

s = p.read_text(encoding="utf-8")
bak = p.with_suffix(".py.bak_one_line_progress")
bak.write_text(s, encoding="utf-8")

# 1. 确保 import time
if "import time" not in s:
    s = s.replace("import random\n", "import random\nimport time\n")

# 2. 替换 train_one_epoch
pattern_train = r"def train_one_epoch\(model, loader, opt, scaler, device, amp: bool, lambda_dice: float, lambda_frac: float, epoch: int, print_every: int\):.*?\n\n@torch\.no_grad\(\)"
new_train = """def train_one_epoch(model, loader, opt, scaler, device, amp: bool, lambda_dice: float, lambda_frac: float, epoch: int, print_every: int):
    model.train()
    total = 0.0
    n = 0
    total_batches = len(loader)
    t0 = time.time()

    last_bce = 0.0
    last_dice = 0.0
    last_frac = 0.0

    for step, b in enumerate(loader, 1):
        x = b["x"].to(device, non_blocking=True)
        y = b["y"].to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=amp and device.type == "cuda"):
            logits = model(x)
            bce = F.binary_cross_entropy_with_logits(logits, y)
            dice = dice_loss_with_logits(logits, y)
            frac = torch.mean(torch.abs(torch.sigmoid(logits).mean(dim=(1,2,3)) - y.mean(dim=(1,2,3))))
            loss = bce + lambda_dice * dice + lambda_frac * frac

        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

        bs = x.size(0)
        total += float(loss.detach().cpu()) * bs
        n += bs

        last_bce = float(bce.detach().cpu())
        last_dice = float(dice.detach().cpu())
        last_frac = float(frac.detach().cpu())

        if print_every > 0 and (step == 1 or step % print_every == 0 or step == total_batches):
            elapsed = max(time.time() - t0, 1e-6)
            speed = step / elapsed
            pct = 100.0 * step / max(1, total_batches)
            msg = (
                f"\\r[Epoch {epoch:04d}] "
                f"train {step:4d}/{total_batches:<4d} {pct:6.2f}% "
                f"loss={total / max(1, n):.6f} "
                f"bce={last_bce:.4f} dice_loss={last_dice:.4f} frac={last_frac:.4f} "
                f"{speed:.2f} batch/s"
            )
            print(msg, end="", flush=True)

    print("", flush=True)
    return total / max(1, n)


@torch.no_grad()"""
s2, n_train = re.subn(pattern_train, new_train, s, flags=re.S)
if n_train != 1:
    raise RuntimeError(f"替换 train_one_epoch 失败，匹配数量={n_train}")

s = s2

# 3. 替换 evaluate
pattern_eval = r"@torch\.no_grad\(\)\ndef evaluate\(model, loader, device, amp: bool, print_every: int = 50\):.*?\n\n\ndef main\(\):"
new_eval = """@torch.no_grad()
def evaluate(model, loader, device, amp: bool, print_every: int = 50, name: str = "eval", epoch: int = 0):
    model.eval()
    losses, ious, dices, fmaes = [], [], [], []
    total_batches = len(loader)
    t0 = time.time()

    for step, b in enumerate(loader, 1):
        x = b["x"].to(device, non_blocking=True)
        y = b["y"].to(device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=amp and device.type == "cuda"):
            logits = model(x)
            bce = F.binary_cross_entropy_with_logits(logits, y)
            dice_l = dice_loss_with_logits(logits, y)
            loss = bce + dice_l

        losses.append(float(loss.detach().cpu()))
        ious.append(iou_from_logits(logits, y))
        dices.append(1.0 - float(dice_l.detach().cpu()))
        fmaes.append(frac_mae_from_logits(logits, y))

        if print_every > 0 and (step == 1 or step % print_every == 0 or step == total_batches):
            elapsed = max(time.time() - t0, 1e-6)
            speed = step / elapsed
            pct = 100.0 * step / max(1, total_batches)
            msg = (
                f"\\r[Epoch {epoch:04d}] "
                f"{name:<5s} {step:4d}/{total_batches:<4d} {pct:6.2f}% "
                f"loss={float(np.mean(losses)):.6f} "
                f"iou={float(np.mean(ious)):.4f} "
                f"dice={float(np.mean(dices)):.4f} "
                f"fmae={float(np.mean(fmaes)):.4f} "
                f"{speed:.2f} batch/s"
            )
            print(msg, end="", flush=True)

    print("", flush=True)
    return {
        "loss": float(np.mean(losses)) if losses else 0.0,
        "iou": float(np.mean(ious)) if ious else 0.0,
        "dice": float(np.mean(dices)) if dices else 0.0,
        "frac_mae": float(np.mean(fmaes)) if fmaes else 0.0,
    }


def main():"""
s2, n_eval = re.subn(pattern_eval, new_eval, s, flags=re.S)
if n_eval != 1:
    raise RuntimeError(f"替换 evaluate 失败，匹配数量={n_eval}")

s = s2

# 4. 把 eval-every 默认改成 1
s = s.replace('ap.add_argument("--eval-every", type=int, default=5)', 'ap.add_argument("--eval-every", type=int, default=1, help="每多少个 epoch 做一次完整评价；建议保持 1")')

# 5. 替换 main 中的 evaluate 调用逻辑
old_block = """        if ep == 1 or ep % args.eval_every == 0 or ep == args.epochs:
            tr = evaluate(model, train_loader, device, args.amp, print_every=max(args.print_every * 5, 50))
            va = evaluate(model, val_loader, device, args.amp, print_every=max(args.print_every * 5, 50))
            score = va["iou"] + 0.5 * va["dice"] - va["frac_mae"]

            row = {
                "epoch": ep,
                "train_loss": loss,
                **{f"train_{k}": v for k, v in tr.items()},
                **{f"val_{k}": v for k, v in va.items()},
                "score": score,
            }
            history.append(row)
            pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)

            print(
                f"Epoch {ep:04d} loss={loss:.6f} | "
                f"train iou={tr['iou']:.4f} dice={tr['dice']:.4f} fmae={tr['frac_mae']:.4f} | "
                f"val iou={va['iou']:.4f} dice={va['dice']:.4f} fmae={va['frac_mae']:.4f} score={score:.4f}",
                flush=True,
            )

            if score > best_score:
                best_score = score
                torch.save({
                    "model": model.state_dict(),
                    "base_ch": args.base_ch,
                    "in_ch": 6,
                    "estore_mean": stats["mean"],
                    "estore_std": stats["std"],
                    "temp_mean": temp_mean,
                    "temp_std": temp_std,
                    "input_channels": [
                        "E_store_log10_norm",
                        "GB_mask",
                        "distance_to_GB_norm",
                        "grain_size_norm",
                        "target_fraction",
                        "temperature_norm",
                    ],
                    "args": vars(args),
                    "score": best_score,
                    "epoch": ep,
                    "cached": True,
                }, best_path)
                print("[BEST]", best_path, flush=True)"""

new_block = """        do_eval = (ep == 1 or ep % args.eval_every == 0 or ep == args.epochs)
        if do_eval:
            tr = evaluate(model, train_loader, device, args.amp, print_every=max(args.print_every * 5, 50), name="train", epoch=ep)
            va = evaluate(model, val_loader, device, args.amp, print_every=max(args.print_every * 5, 50), name="val", epoch=ep)
            score = va["iou"] + 0.5 * va["dice"] - va["frac_mae"]

            is_best = score > best_score

            row = {
                "epoch": ep,
                "train_loss": loss,
                **{f"train_{k}": v for k, v in tr.items()},
                **{f"val_{k}": v for k, v in va.items()},
                "score": score,
                "is_best": bool(is_best),
            }
            history.append(row)
            pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)

            print(
                f"[EPOCH {ep:04d}/{args.epochs:04d}] "
                f"loss={loss:.6f} | "
                f"train: iou={tr['iou']:.4f} dice={tr['dice']:.4f} fmae={tr['frac_mae']:.4f} loss={tr['loss']:.4f} | "
                f"val: iou={va['iou']:.4f} dice={va['dice']:.4f} fmae={va['frac_mae']:.4f} loss={va['loss']:.4f} | "
                f"score={score:.4f} best={best_score:.4f} "
                f"{'[BEST]' if is_best else ''}",
                flush=True,
            )

            if is_best:
                best_score = score
                torch.save({
                    "model": model.state_dict(),
                    "base_ch": args.base_ch,
                    "in_ch": 6,
                    "estore_mean": stats["mean"],
                    "estore_std": stats["std"],
                    "temp_mean": temp_mean,
                    "temp_std": temp_std,
                    "input_channels": [
                        "E_store_log10_norm",
                        "GB_mask",
                        "distance_to_GB_norm",
                        "grain_size_norm",
                        "target_fraction",
                        "temperature_norm",
                    ],
                    "args": vars(args),
                    "score": best_score,
                    "epoch": ep,
                    "cached": True,
                }, best_path)
                print(f"[SAVE BEST] {best_path}", flush=True)"""

if old_block not in s:
    raise RuntimeError("替换 main eval block 失败：未找到旧代码块。可能脚本版本和我给的不一致。")

s = s.replace(old_block, new_block)

p.write_text(s, encoding="utf-8")
print("[OK] patched:", p)
print("[BAK]", bak)
print("现在每个 epoch 都会：训练一行动态刷新、评价一行动态刷新、最后输出一行完整指标。")
