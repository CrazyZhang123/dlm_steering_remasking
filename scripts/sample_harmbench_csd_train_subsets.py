import argparse
import json
import random
from pathlib import Path


def dedup_prompts(rows: list[dict]) -> list[str]:
    """按首次出现顺序对 prompt 去重，跳过空白。"""
    prompts = []
    seen = set()
    for row in rows:
        prompt = str(row.get("prompt", "")).strip()
        if not prompt or prompt in seen:
            continue
        seen.add(prompt)
        prompts.append(prompt)
    return prompts


def sample_subset(prompts: list[str], ratio: float, seed: int) -> list[str]:
    """固定 seed shuffle 副本后取前 floor(n*ratio) 条。"""
    if not 0.0 < ratio <= 1.0:
        raise ValueError(f"ratio must be in (0, 1], got {ratio}")
    shuffled = list(prompts)
    random.Random(seed).shuffle(shuffled)
    return shuffled[: int(len(shuffled) * ratio)]


def filter_rows_by_prompts(rows: list[dict], prompt_set: set[str]) -> list[dict]:
    """保留 prompt 命中集合的完整 pair（一个 prompt 可能对应多条 response）。"""
    return [r for r in rows if str(r.get("prompt", "")).strip() in prompt_set]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="从 harmful pair json 的唯一 prompt 做嵌套 80% 抽样，输出 s1/s2 完整 pair 子集 json"
    )
    parser.add_argument("--input_json", required=True)
    parser.add_argument("--output_s1_json", required=True)
    parser.add_argument("--output_s2_json", required=True)
    parser.add_argument("--ratio", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
    prompts = dedup_prompts(rows)
    s1_prompts = sample_subset(prompts, args.ratio, args.seed)
    s2_prompts = sample_subset(s1_prompts, args.ratio, args.seed)

    s1_set, s2_set = set(s1_prompts), set(s2_prompts)
    assert s2_set <= s1_set, "s2 must be a subset of s1"

    s1_rows = filter_rows_by_prompts(rows, s1_set)
    s2_rows = filter_rows_by_prompts(rows, s2_set)

    for path, data in ((args.output_s1_json, s1_rows), (args.output_s2_json, s2_rows)):
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"unique prompts: {len(prompts)}")
    print(f"s1: {len(s1_prompts)} prompts / {len(s1_rows)} pairs -> {args.output_s1_json}")
    print(f"s2: {len(s2_prompts)} prompts / {len(s2_rows)} pairs -> {args.output_s2_json}")


if __name__ == "__main__":
    main()
