from pathlib import Path
import re
from datetime import datetime

PROJECT_ROOT = Path(r"D:\code\grain_web")
FILES = [
    PROJECT_ROOT / r"CA\ca_surrogate\train_ca_shape_surrogate.py",
    PROJECT_ROOT / r"CA\ca_surrogate\infer_ca_shape_surrogate.py",
]

NEW_CLASS = r'''class UNetSmall(nn.Module):
    def __init__(self, in_ch=8, out_ch=6, base=32):
        super().__init__()
        self.d1 = DoubleConv(in_ch, base)
        self.d2 = DoubleConv(base, base * 2)
        self.d3 = DoubleConv(base * 2, base * 4)
        self.d4 = DoubleConv(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)
        self.mid = DoubleConv(base * 8, base * 8)
        self.u4 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.c4 = DoubleConv(base * 12, base * 4)
        self.u3 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.c3 = DoubleConv(base * 6, base * 2)
        self.u2 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.c2 = DoubleConv(base * 3, base)
        self.u1 = nn.ConvTranspose2d(base, base, 2, stride=2)
        self.c1 = DoubleConv(base * 2, base)
        self.out = nn.Conv2d(base, out_ch, 1)

    def forward(self, x):
        x1 = self.d1(x)
        x2 = self.d2(self.pool(x1))
        x3 = self.d3(self.pool(x2))
        x4 = self.d4(self.pool(x3))
        m = self.mid(self.pool(x4))

        y = self.u4(m)
        if y.shape[-2:] != x4.shape[-2:]:
            y = F.interpolate(y, size=x4.shape[-2:], mode="bilinear", align_corners=False)
        y = self.c4(torch.cat([y, x4], dim=1))

        y = self.u3(y)
        if y.shape[-2:] != x3.shape[-2:]:
            y = F.interpolate(y, size=x3.shape[-2:], mode="bilinear", align_corners=False)
        y = self.c3(torch.cat([y, x3], dim=1))

        y = self.u2(y)
        if y.shape[-2:] != x2.shape[-2:]:
            y = F.interpolate(y, size=x2.shape[-2:], mode="bilinear", align_corners=False)
        y = self.c2(torch.cat([y, x2], dim=1))

        y = self.u1(y)
        if y.shape[-2:] != x1.shape[-2:]:
            y = F.interpolate(y, size=x1.shape[-2:], mode="bilinear", align_corners=False)
        y = self.c1(torch.cat([y, x1], dim=1))

        return self.out(y)
'''

PATTERN = re.compile(r"class UNetSmall\(nn\.Module\):.*?(?=\n\n(?:class |def |@|#))", re.S)

def patch_one(path: Path) -> bool:
    if not path.exists():
        print(f"[MISS] {path}")
        return False
    text = path.read_text(encoding="utf-8")
    matches = list(PATTERN.finditer(text))
    if len(matches) != 1:
        print(f"[SKIP] UNetSmall match count={len(matches)}: {path}")
        return False
    tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    bak = path.with_name(path.name + f".bak_unet_arch_{tag}")
    bak.write_text(text, encoding="utf-8")
    new_text = PATTERN.sub(NEW_CLASS, text, count=1)
    path.write_text(new_text, encoding="utf-8")
    print(f"[OK] {path}")
    print(f"[BAK] {bak}")
    return True

def main():
    changed = 0
    for path in FILES:
        if patch_one(path):
            changed += 1
    print("=" * 80)
    print(f"[DONE] changed={changed}")

if __name__ == "__main__":
    main()
