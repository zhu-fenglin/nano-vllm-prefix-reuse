"""在服务器仓库根目录执行 python tools/compare_prefix_versions.py。

从本地 Git 读出请求取消版本，在临时目录运行基线。当前版本直接读取工作区。
只比较 CPU 调度，不需要提交或切换分支。
"""
from io import BytesIO
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


BASE = "5b84ceb92fb59edab34ce56f25f5f7352cfb205e"
ROOT = Path(__file__).resolve().parents[1]
CHECK = ROOT / "tests/check_prefix_scheduler.py"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def run(folder, baseline):
    label = BASE[:7] if baseline else "当前工作区"
    print(f"\n=== {label} ===", flush=True)
    for name in ("scheduler.py", "block_manager.py"):
        path = folder / "nanovllm" / "engine" / name
        digest = git("hash-object", "--no-filters", str(path)).decode().strip()
        print(name, digest[:12], flush=True)
    # 两轮用独立解释器，显式指定源码目录，避免误用另一个版本或已安装的同名包。
    launcher = """
import importlib.util, pathlib, runpy, sys
root = pathlib.Path(sys.argv.pop(1)).resolve()
sys.path.insert(0, str(root))
spec = importlib.util.find_spec("nanovllm")
if not spec or not spec.origin or pathlib.Path(spec.origin).resolve().parent != root / "nanovllm":
    raise ImportError(f"没有找到预期版本的 nanovllm，目录为 {root}")
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""
    cmd = [sys.executable, "-I", "-X", "utf8", "-B", "-u", "-c", launcher, str(folder), str(CHECK)]
    if baseline:
        cmd.append("--baseline")
    subprocess.run(cmd, cwd=folder, check=True)


def main():
    if not CHECK.is_file():
        raise FileNotFoundError(f"找不到 {CHECK}")
    archive = git("-c", "core.autocrlf=false", "archive", "--format=zip", BASE, "--", "nanovllm")
    with TemporaryDirectory(prefix="nano-prefix-") as temp:
        with ZipFile(BytesIO(archive)) as package:
            package.extractall(temp)
        run(Path(temp), True)
    run(ROOT, False)
    print("\n两版调度检查均通过。此处未运行 GPU，也未测量延迟。")


if __name__ == "__main__":
    main()
