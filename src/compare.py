"""Phase2 比較検証スクリプト。

Claude API版（defects_classified.csv）と
ローカルLLM版（defects_classified_local.csv）の精度を比較する。

機能:
1. accuracy 比較
2. ラベル別一致率の比較表
3. 両者の予測が食い違った件数と代表例3件
4. 専門用語の揺れへの耐性テスト
5. プロンプトチューニング効果（分類体系あり/なし）
6. 処理時間の計測（10/50/100件）

CLIサブコマンド:
- summary    : 既存CSVを比較して 1〜4 を出力
- prompt-eval: API分類を分類体系あり/なしで実行して 5 を計測
- benchmark  : 10/50/100件で API版/ローカル版を実行して 6 を計測
"""
from __future__ import annotations

import argparse
import csv
import logging
import time
from collections import Counter, defaultdict
from pathlib import Path

from classifier import (
    INPUT_PATH,
    OUTPUT_FIELDS,
    build_system_prompt,
    classify_batch,
    get_client,
    label_keys,
    load_taxonomy,
    merge_predictions,
    read_rows,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# パス
BASE_DIR = Path(__file__).resolve().parent.parent
CLAUDE_CSV = BASE_DIR / "data" / "defects_classified.csv"
LOCAL_CSV = BASE_DIR / "data" / "defects_classified_local.csv"
BENCHMARK_CSV = BASE_DIR / "data" / "benchmark_results.csv"

# 揺れ表現のテスト対象（bearing_noise の言い換え群）
WOBBLE_PHRASES = [
    "異音がする", "ガタガタ音", "キーキー鳴る",
    "回転時に音が変", "振動が大きい",
]
WOBBLE_TRUE_LABEL = "bearing_noise"


# ────────────────────────────────────────────────────────────
# 1〜2: 全体・ラベル別 accuracy
# ────────────────────────────────────────────────────────────

def compute_accuracy(rows: list[dict]) -> tuple[int, int, float]:
    """全体一致率（predicted_label空はスキップ）。"""
    evaluated = [r for r in rows if r.get("predicted_label")]
    correct = sum(1 for r in evaluated if r["true_label"] == r["predicted_label"])
    total = len(evaluated)
    return correct, total, (correct / total if total else 0.0)


def per_label_accuracy(rows: list[dict]) -> dict[str, tuple[int, int, float]]:
    """ラベル別一致率 {label: (correct, total, rate)}."""
    by_label: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row.get("predicted_label"):
            by_label[row["true_label"]].append(row)
    return {
        label: (
            sum(1 for r in subset if r["true_label"] == r["predicted_label"]),
            len(subset),
            sum(1 for r in subset if r["true_label"] == r["predicted_label"])
            / max(len(subset), 1),
        )
        for label, subset in by_label.items()
    }


# ────────────────────────────────────────────────────────────
# 3: 予測の食い違い検出
# ────────────────────────────────────────────────────────────

def disagreements(claude_rows: list[dict], local_rows: list[dict]) -> list[dict]:
    """両モデルの predicted_label が食い違った行を返す。"""
    local_by_id = {r["id"]: r for r in local_rows}
    diffs: list[dict] = []
    for cr in claude_rows:
        lr = local_by_id.get(cr["id"])
        if not lr:
            continue
        if cr.get("predicted_label") and lr.get("predicted_label"):
            if cr["predicted_label"] != lr["predicted_label"]:
                diffs.append({
                    "id": cr["id"],
                    "description": cr["defect_description"],
                    "true_label": cr["true_label"],
                    "claude_pred": cr["predicted_label"],
                    "local_pred": lr["predicted_label"],
                })
    return diffs


# ────────────────────────────────────────────────────────────
# 4: 揺れ表現の耐性
# ────────────────────────────────────────────────────────────

def wobble_accuracy(
    rows: list[dict], phrases: list[str] = WOBBLE_PHRASES,
    target_label: str = WOBBLE_TRUE_LABEL,
) -> tuple[int, int, float]:
    """揺れ表現のみ抽出して個別accuracyを算出する。

    Args:
        rows: 分類結果行
        phrases: 揺れフレーズ群
        target_label: 期待される正解ラベル

    Returns:
        (正解数, 該当行数, 正解率)
    """
    target_rows = [
        r for r in rows
        if any(p in r["defect_description"] for p in phrases)
        and r.get("predicted_label")
    ]
    correct = sum(1 for r in target_rows if r["predicted_label"] == target_label)
    total = len(target_rows)
    return correct, total, (correct / total if total else 0.0)


# ────────────────────────────────────────────────────────────
# 5: プロンプトチューニング効果
# ────────────────────────────────────────────────────────────

def naive_system_prompt() -> str:
    """分類体系を渡さない最小プロンプト（チューニング前のベースライン）。"""
    return (
        "あなたは製造業の品質管理担当者です。\n"
        "与えられた不良内容を適切なカテゴリに分類してください。\n"
        '{"results": [{"id": <int>, "predicted_label": "<分類名>", '
        '"confidence": "high/medium/low", "sub_category": "", '
        '"estimated_cause": "", "countermeasure": ""}]} '
        "の形式のJSONのみで返答してください。"
    )


def evaluate_prompt_variants(
    rows: list[dict], categories: list[dict], client=None,
) -> dict[str, tuple[int, int, float]]:
    """分類体系あり/なし両方で実行して accuracy を比較する。"""
    if client is None:
        client = get_client()

    valid_labels = set(label_keys(categories))
    results: dict[str, tuple[int, int, float]] = {}

    for variant_name, system_prompt in [
        ("with_taxonomy", build_system_prompt(categories)),
        ("naive", naive_system_prompt()),
    ]:
        logger.info("variant=%s で分類実行", variant_name)
        all_preds: list[dict] = []
        for start in range(0, len(rows), 10):
            batch = rows[start:start + 10]
            all_preds.extend(classify_batch(client, batch, system_prompt))
        merged = merge_predictions(rows, all_preds, valid_labels)
        results[variant_name] = compute_accuracy(merged)

    return results


# ────────────────────────────────────────────────────────────
# 6: 処理時間ベンチマーク
# ────────────────────────────────────────────────────────────

def benchmark_claude(
    rows: list[dict], categories: list[dict], client=None,
) -> float:
    """Claude APIで rows を分類した経過秒数を返す。"""
    if client is None:
        client = get_client()
    system_prompt = build_system_prompt(categories)

    start = time.perf_counter()
    for s in range(0, len(rows), 10):
        classify_batch(client, rows[s:s + 10], system_prompt)
    return time.perf_counter() - start


def benchmark_local(rows: list[dict], categories: list[dict]) -> float:
    """ローカルLLMで rows を分類した経過秒数を返す。"""
    # 遅延importでテスト時の依存を減らす
    from classifier_local import (
        build_local_system_prompt,
        classify_one,
    )

    system_prompt = build_local_system_prompt(categories)
    valid_labels = set(label_keys(categories))

    start = time.perf_counter()
    for row in rows:
        classify_one(row["defect_description"], system_prompt, valid_labels)
    return time.perf_counter() - start


def run_benchmark(rows: list[dict], categories: list[dict]) -> list[dict]:
    """10/50/100件で Claude/Local の処理時間を計測。"""
    results: list[dict] = []
    for n in (10, 50, 100):
        subset = rows[:n]
        logger.info("benchmark n=%d", n)
        results.append({
            "n": n,
            "claude_seconds": benchmark_claude(subset, categories),
            "local_seconds": benchmark_local(subset, categories),
        })
    return results


# ────────────────────────────────────────────────────────────
# 出力
# ────────────────────────────────────────────────────────────

def print_summary(claude_rows: list[dict], local_rows: list[dict]) -> None:
    """サマリーモードの出力（仕様書の1〜4）。"""
    cc, ct, ca = compute_accuracy(claude_rows)
    lc, lt, la = compute_accuracy(local_rows)
    print("=" * 70)
    print("[1] 全体accuracy比較")
    print(f"  Claude API: {cc}/{ct} = {ca:.1%}")
    print(f"  Local LLM : {lc}/{lt} = {la:.1%}")

    print("\n[2] ラベル別一致率")
    cp, lp = per_label_accuracy(claude_rows), per_label_accuracy(local_rows)
    print(f"  {'label':22} | {'Claude':12} | {'Local':12}")
    print("  " + "-" * 50)
    for label in sorted(set(list(cp.keys()) + list(lp.keys()))):
        c = cp.get(label, (0, 0, 0.0))
        l = lp.get(label, (0, 0, 0.0))
        print(f"  {label:22} | {c[0]}/{c[1]:>3} ({c[2]:.0%}) | "
              f"{l[0]}/{l[1]:>3} ({l[2]:.0%})")

    diffs = disagreements(claude_rows, local_rows)
    print(f"\n[3] 食い違い件数: {len(diffs)} 件")
    for d in diffs[:3]:
        print(f"  id={d['id']} 「{d['description']}」")
        print(f"    true={d['true_label']} / claude={d['claude_pred']} / "
              f"local={d['local_pred']}")

    print("\n[4] 揺れ表現耐性 (bearing_noise系の言い換え)")
    for name, rows in [("Claude", claude_rows), ("Local", local_rows)]:
        c, t, r = wobble_accuracy(rows)
        print(f"  {name}: {c}/{t} = {r:.1%}")
    print("=" * 70)


def save_benchmark(results: list[dict], path: Path) -> None:
    """ベンチマーク結果をCSVで保存。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["n", "claude_seconds", "local_seconds"])
        writer.writeheader()
        writer.writerows(results)


# ────────────────────────────────────────────────────────────
# CLI
# ────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    """CLIエントリポイント。"""
    parser = argparse.ArgumentParser(description="Claude vs Local 比較検証")
    parser.add_argument(
        "mode",
        choices=["summary", "prompt-eval", "benchmark"],
        help="summary=既存CSV比較 / prompt-eval=分類体系あり/なし / benchmark=処理時間",
    )
    args = parser.parse_args(argv)

    if args.mode == "summary":
        if not CLAUDE_CSV.exists() or not LOCAL_CSV.exists():
            logger.error("分類結果CSVが揃っていません: 先に classifier.py / "
                         "classifier_local.py を実行してください")
            return 1
        with CLAUDE_CSV.open("r", encoding="utf-8") as f:
            claude_rows = list(csv.DictReader(f))
        with LOCAL_CSV.open("r", encoding="utf-8") as f:
            local_rows = list(csv.DictReader(f))
        print_summary(claude_rows, local_rows)

    elif args.mode == "prompt-eval":
        rows = read_rows(INPUT_PATH)
        categories = load_taxonomy()
        results = evaluate_prompt_variants(rows, categories)
        print("[5] プロンプトチューニング効果")
        for variant, (correct, total, rate) in results.items():
            print(f"  {variant:15} : {correct}/{total} = {rate:.1%}")

    elif args.mode == "benchmark":
        rows = read_rows(INPUT_PATH)
        categories = load_taxonomy()
        results = run_benchmark(rows, categories)
        save_benchmark(results, BENCHMARK_CSV)
        print("[6] 処理時間ベンチマーク")
        print(f"  {'n':>4} | {'Claude(s)':>12} | {'Local(s)':>12}")
        for r in results:
            print(f"  {r['n']:>4} | {r['claude_seconds']:>12.2f} | "
                  f"{r['local_seconds']:>12.2f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
