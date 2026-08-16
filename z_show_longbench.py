"""独立评测脚本：对已生成的 LongBench 预测结果(pred/<tag>/*.jsonl)重新打分。

用法:
    python z_eval_results.py <pred_dir>
    python z_eval_results.py            # 默认评测下面的 DEFAULT_PRED_DIR

会读取指定目录下所有 *.jsonl(排除 result.json)，按数据集对应的 metric 打分，
并把结果写到该目录下的 result.json，同时打印到终端。
"""
import os
import sys
import json

from utils_longbench.metrics import (
    qa_f1_score,
    rouge_zh_score,
    qa_f1_zh_score,
    rouge_score,
    classification_score,
    retrieval_score,
    retrieval_zh_score,
    count_score,
    code_sim_score,
)

# 默认待评测目录，可通过命令行第一个参数覆盖
DEFAULT_PRED_DIR = "pred/llama3-8b_8192_bs16_20260817-000551"

dataset2metric = {
    "narrativeqa": qa_f1_score,
    "qasper": qa_f1_score,
    "multifieldqa_en": qa_f1_score,
    "multifieldqa_zh": qa_f1_zh_score,
    "hotpotqa": qa_f1_score,
    "2wikimqa": qa_f1_score,
    "musique": qa_f1_score,
    "dureader": rouge_zh_score,
    "gov_report": rouge_score,
    "qmsum": rouge_score,
    "multi_news": rouge_score,
    "vcsum": rouge_zh_score,
    "trec": classification_score,
    "triviaqa": qa_f1_score,
    "samsum": rouge_score,
    "lsht": classification_score,
    "passage_retrieval_en": retrieval_score,
    "passage_count": count_score,
    "passage_retrieval_zh": retrieval_zh_score,
    "lcc": code_sim_score,
    "repobench-p": code_sim_score,
}


def scorer(dataset, predictions, answers, all_classes):
    total_score = 0.0
    for prediction, ground_truths in zip(predictions, answers):
        score = 0.0
        # few-shot 任务只取模型输出的第一行作为答案
        if dataset in ["trec", "triviaqa", "samsum", "lsht"]:
            prediction = prediction.lstrip("\n").split("\n")[0]
        for ground_truth in ground_truths:
            score = max(
                score,
                dataset2metric[dataset](prediction,
                                        ground_truth,
                                        all_classes=all_classes),
            )
        total_score += score
    if len(predictions) == 0:
        return 0.0
    return round(100 * total_score / len(predictions), 2)


def eval_dir(pred_dir):
    if not os.path.isdir(pred_dir):
        raise FileNotFoundError(f"目录不存在: {pred_dir}")

    all_files = sorted(os.listdir(pred_dir))
    scores = dict()

    print("Evaluating on:", pred_dir)
    for filename in all_files:
        if not filename.endswith(".jsonl"):
            continue
        dataset = filename[:-len(".jsonl")]
        if dataset not in dataset2metric:
            print(f"  [skip] 未知数据集(无对应 metric): {filename}")
            continue

        predictions, answers = [], []
        all_classes = None
        with open(os.path.join(pred_dir, filename), "r",
                  encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                predictions.append(data["pred"])
                answers.append(data["answers"])
                all_classes = data.get("all_classes")

        score = scorer(dataset, predictions, answers, all_classes)
        scores[dataset] = score
        print(f"  {dataset:<22} {score:>6.2f}  (n={len(predictions)})")

    if scores:
        scores["avg"] = round(sum(scores.values()) / len(scores), 2)

    out_path = os.path.join(pred_dir, "result.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(scores, f, ensure_ascii=False, indent=4)

    print("-" * 40)
    print(json.dumps(scores, ensure_ascii=False, indent=4))
    print(f"结果已保存到: {out_path}")
    return scores


def main():
    pred_dir = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PRED_DIR
    eval_dir(pred_dir)


if __name__ == "__main__":
    main()
