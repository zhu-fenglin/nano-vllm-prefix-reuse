import argparse
from contextlib import closing
from pathlib import Path
import torch
from nanovllm import LLM
from .checks import cancel_checks, check_idle, stream_text
from .measure import benchmark, verify
from .versions import versions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["cancel", "stream", "verify", "bench"])
    parser.add_argument("--model", default="~/huggingface/Qwen3-0.6B")
    parser.add_argument("--prompt", default="请用两句话解释为什么要缓存 KV。")
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--out", default="nano_trials.jsonl")
    parser.add_argument("--util", type=float, default=1.00)
    args = parser.parse_args()
    if not __debug__ or args.repeats < 1 or (args.stop_after is not None and args.stop_after < 1):
        parser.error("请启用 Python 断言，次数必须为正数")
    if args.mode == "bench" and Path(args.out).exists():
        parser.error("结果文件已存在，请用 --out 指定新文件")
    path = Path(args.model).expanduser().resolve(strict=True)
    if args.mode in ("verify", "bench"):
        versions()
    print(f"mode={args.mode} model={path} torch={torch.__version__} cuda={torch.version.cuda} "
          f"gpu={torch.cuda.get_device_name(0)}")
    llm = LLM(str(path), enforce_eager=True, tensor_parallel_size=1, max_num_seqs=4,
              max_num_batched_tokens=4096, max_model_len=1024, gpu_memory_utilization=args.util)
    if args.mode == "cancel":
        cancel_checks(llm)
    elif args.mode == "stream":
        size = len(llm.tokenizer.apply_chat_template([{"role": "user", "content": args.prompt}],
                                                     tokenize=True, add_generation_prompt=True))
        if size + 96 > 1024:
            parser.error("请缩短演示输入，预留 96 个生成位置")
        count = 0
        with closing(stream_text(llm, args.prompt, stop_after=args.stop_after)) as events:
            for _, _, delta in events:
                print(delta, end="", flush=True)
                count += 1
        check_idle(llm)
        print(f"\n输出 {count} 个 token，KV 块已归还")
    elif args.mode == "verify":
        if not verify(llm):
            raise SystemExit(2)
    else:
        benchmark(llm, args.repeats, args.out)


if __name__ == "__main__":
    main()
