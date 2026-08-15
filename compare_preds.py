"""
对比两次 LongBench 预测结果 (例如 bs=1 vs bs=4) 是否一致.

用法:
  python compare_preds.py <dir_bs1> <dir_bs4>
例如:
  python compare_preds.py pred/llama-3.1-8b-instruct_8192_bs1 pred/llama-3.1-8b-instruct_8192_bs4

会逐数据集、逐样本对比 pred 字段, 报告:
  - 完全一致的样本比例
  - 不一致样本的前几个示例
"""
import os
import sys
import json


def load_preds(path):
    """返回 {dataset: [pred_str, ...]}"""
    result = {}
    if not os.path.isdir(path):
        print(f"[错误] 目录不存在: {path}")
        sys.exit(1)
    for fn in sorted(os.listdir(path)):
        if not fn.endswith(".jsonl"):
            continue
        ds = fn[:-len(".jsonl")]
        preds = []
        with open(os.path.join(path, fn), "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                preds.append(json.loads(line)["pred"])
        result[ds] = preds
    return result


def main():
    if len(sys.argv) != 3:
        print("用法: python compare_preds.py <dir_bs1> <dir_bs4>")
        sys.exit(1)
    dir1, dir2 = sys.argv[1], sys.argv[2]
    p1 = load_preds(dir1)
    p2 = load_preds(dir2)

    common = sorted(set(p1) & set(p2))
    if not common:
        print("[错误] 两个目录没有共同的数据集文件")
        sys.exit(1)

    print(f"对比目录:\n  A = {dir1}\n  B = {dir2}\n")
    total_all, same_all = 0, 0
    for ds in common:
        a, b = p1[ds], p2[ds]
        n = min(len(a), len(b))
        if len(a) != len(b):
            print(f"[警告] {ds}: 样本数不同 A={len(a)} B={len(b)}, 只比前 {n} 条")
        same = sum(1 for i in range(n) if a[i] == b[i])
        total_all += n
        same_all += same
        rate = 100.0 * same / n if n else 0.0
        print(f"[{ds}] 一致 {same}/{n} ({rate:.1f}%)")
        # 打印前 3 个不一致示例
        shown = 0
        for i in range(n):
            if a[i] != b[i]:
                print(f"    #{i} 不一致:")
                print(f"      A: {a[i][:120]!r}")
                print(f"      B: {b[i][:120]!r}")
                shown += 1
                if shown >= 3:
                    break

    print("\n" + "=" * 50)
    rate = 100.0 * same_all / total_all if total_all else 0.0
    print(f"总体: 一致 {same_all}/{total_all} ({rate:.1f}%)")
    print("=" * 50)
    if rate == 100.0:
        print("结论: 完全一致, 多 batch 可安全使用.")
    elif rate >= 98.0:
        print("结论: 基本一致(仅浮点抖动级差异), 多 batch 通常可用, 建议再看评测分数.")
    else:
        print("结论: 存在系统性差异, 多 batch 有问题(很可能是 left padding 破坏了")
        print("      key_mean 的前4 token attention-sink 逻辑), 不建议直接使用.")


if __name__ == "__main__":
    main()
