"""在同一模型进程内加载两套调度代码，保持 Sequence 和模型执行路径相同。"""
from functools import lru_cache
import hashlib
from pathlib import Path
import subprocess
from types import ModuleType

from nanovllm.engine import block_manager, scheduler


BASE = "5b84ceb92fb59edab34ce56f25f5f7352cfb205e"
ROOT = Path.cwd().resolve()  # 从 nano-vLLM 仓库根目录调用各入口。
EXPECTED = {"block_manager": "a48989ca0904", "scheduler": "67be7e8c1e03"}


def blob_id(data):
    header = f"blob {len(data)}".encode() + b"\0"
    return hashlib.sha1(header + data).hexdigest()[:12]


def read_baseline(name):
    path = f"nanovllm/engine/{name}.py"
    source = subprocess.check_output(["git", "show", f"{BASE}:{path}"], cwd=ROOT)
    if blob_id(source) != EXPECTED[name]:
        raise RuntimeError(f"基线 {path} 与已核验的版本不符")
    # 仅加载本地固定提交中已核对 Git 对象哈希的两个文件。保留原模块不变。
    module = ModuleType(f"{__package__}.baseline_{name}")
    exec(compile(source, f"{BASE[:7]}/{path}", "exec"), module.__dict__)
    return module


@lru_cache(maxsize=1)
def versions():
    for module in (scheduler, block_manager):
        path = Path(module.__file__).resolve()
        if path.parent != ROOT / "nanovllm" / "engine":
            raise RuntimeError(f"导入了其他目录下的引擎文件 {path}")
        name = path.stem
        print(f"{path.name} baseline={EXPECTED[name]} current={blob_id(path.read_bytes())}")
    if not hasattr(block_manager.BlockManager, "plan_allocation"):
        raise RuntimeError("当前工作区没有同批前缀复用所需的 plan_allocation")
    old_bm = read_baseline("block_manager")
    old_scheduler = read_baseline("scheduler")
    # Scheduler.__init__ 在其所属模块查找 BlockManager。仅替换基线模块内的引用。
    old_scheduler.BlockManager = old_bm.BlockManager
    assert scheduler.BlockManager is block_manager.BlockManager
    assert not hasattr(old_bm.BlockManager, "plan_allocation")
    print(f"baseline={BASE} current=working_tree")
    return old_scheduler.Scheduler, scheduler.Scheduler
