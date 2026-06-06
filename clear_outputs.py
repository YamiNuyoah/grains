# clear_outputs.py
# 安全清空 grain_web 的推理输入/输出缓存
# 默认只预览，不删除
# 正式删除请运行：python clear_outputs.py --delete

from pathlib import Path
import shutil
import argparse


PROJECT_ROOT = Path(r"D:\code\grain_web").resolve()
DATA_ROOT = PROJECT_ROOT / "inference" / "data"

TARGET_DIRS = [
    "input",
    "output",
    "srx_input",
    "srx_output",
    "estore_packages",
]


def get_folder_size(path: Path) -> int:
    if not path.exists():
        return 0

    total = 0
    for p in path.rglob("*"):
        try:
            if p.is_file():
                total += p.stat().st_size
        except Exception:
            pass
    return total


def format_size(size_bytes: int) -> str:
    gb = size_bytes / 1024 / 1024 / 1024
    mb = size_bytes / 1024 / 1024

    if gb >= 1:
        return f"{gb:.3f} GB"
    return f"{mb:.2f} MB"


def is_safe_target(path: Path) -> bool:
    try:
        path = path.resolve()
        data_root = DATA_ROOT.resolve()
        return data_root in path.parents or path == data_root
    except Exception:
        return False


def clear_folder(folder: Path, delete: bool):
    folder = folder.resolve()

    if not is_safe_target(folder):
        raise RuntimeError(f"危险路径，已阻止删除: {folder}")

    if not folder.exists():
        print(f"[SKIP] 目录不存在，自动创建: {folder}")
        folder.mkdir(parents=True, exist_ok=True)
        return

    items = list(folder.iterdir())
    size = get_folder_size(folder)

    if not items:
        print(f"[EMPTY] {folder}")
        return

    if not delete:
        print(f"[DRY-RUN] 将清空: {folder}")
        print(f"          项目数: {len(items)}")
        print(f"          大小: {format_size(size)}")
        return

    print(f"[DELETE] 正在清空: {folder}")
    print(f"         项目数: {len(items)}")
    print(f"         大小: {format_size(size)}")

    for item in items:
        try:
            if item.is_dir():
                shutil.rmtree(item)
            else:
                item.unlink()
        except Exception as e:
            print(f"[WARN] 删除失败: {item} | {e}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--delete",
        action="store_true",
        help="真正删除文件。默认不加这个参数时只预览。",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("grain_web output cleaner")
    print(f"PROJECT_ROOT = {PROJECT_ROOT}")
    print(f"DATA_ROOT    = {DATA_ROOT}")
    print(f"MODE         = {'DELETE' if args.delete else 'DRY-RUN'}")
    print("=" * 60)

    for name in TARGET_DIRS:
        folder = DATA_ROOT / name
        clear_folder(folder, delete=args.delete)

    print("=" * 60)

    if args.delete:
        print("清理完成。")
    else:
        print("当前只是预览，没有真正删除。")
        print("确认路径无误后运行：python clear_outputs.py --delete")

    print("=" * 60)


if __name__ == "__main__":
    main()