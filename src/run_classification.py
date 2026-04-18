"""
製造業初期不良データ分類 POC 実行スクリプト

CSVの不良報告を Claude API（またはモック）で4カテゴリ分類し、
正解ラベルと突き合わせて正解率を出力する。

## 使い方

### モード1: モック実行（APIキー不要・動作確認用）
    python -m src.run_classification --input data/sample_defects_20.csv --mode mock

### モード2: Claude API 実行（本番）
    # 環境変数にAPIキーを設定
    export ANTHROPIC_API_KEY="sk-ant-..."

    # 実行
    python -m src.run_classification --input data/sample_defects_20.csv --mode api

### モード3: 結果をCSV出力
    python -m src.run_classification \
        --input data/sample_defects_20.csv \
        --mode api \
        --output results/classification_result.csv
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

# ログ設定
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)

# 定数
VALID_CATEGORIES = ["寸法不良", "外観不良", "機能不良", "材料不良"]
CLAUDE_MODEL = "claude-sonnet-4-20250514"


# ────────────────────────────────────────────────────────────
# データ構造
# ────────────────────────────────────────────────────────────

@dataclass
class DefectRow:
    """CSV1行分の不良レコード"""

    id: str
    inspection_date: str
    product_model: str
    description: str
    expected_category: str


@dataclass
class ClassifyResult:
    """1件の分類結果"""

    id: str
    description: str
    expected: str
    predicted: str
    is_correct: bool
    raw_response: str = ""


# ────────────────────────────────────────────────────────────
# CSV入出力
# ────────────────────────────────────────────────────────────

def load_csv(path: Path) -> list[DefectRow]:
    """CSVを読み込んで DefectRow のリストを返す

    Args:
        path: 入力CSVのパス

    Returns:
        DefectRow のリスト

    Raises:
        FileNotFoundError: CSV が存在しない場合
        ValueError: 必須カラム欠落時
    """
    if not path.exists():
        raise FileNotFoundError(f"CSVが見つかりません: {path}")

    required = {"id", "inspection_date", "product_model",
                "description", "expected_category"}
    rows: list[DefectRow] = []

    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            missing = required - set(reader.fieldnames or [])
            raise ValueError(f"必須カラムが欠けています: {missing}")
        for row in reader:
            rows.append(DefectRow(
                id=row["id"].strip(),
                inspection_date=row["inspection_date"].strip(),
                product_model=row["product_model"].strip(),
                description=row["description"].strip(),
                expected_category=row["expected_category"].strip(),
            ))

    logger.info(f"CSV読み込み完了: {len(rows)}件")
    return rows


def save_results(results: list[ClassifyResult], path: Path) -> None:
    """分類結果をCSV出力する"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "id", "description", "expected", "predicted", "is_correct", "raw_response",
        ])
        for r in results:
            writer.writerow([
                r.id, r.description, r.expected,
                r.predicted, r.is_correct, r.raw_response,
            ])
    logger.info(f"結果をCSV出力: {path}")


# ────────────────────────────────────────────────────────────
# プロンプト構築
# ────────────────────────────────────────────────────────────

CLASSIFICATION_PROMPT = """あなたは製造業の品質管理担当者です。
以下の不良報告を、4つのカテゴリのいずれか1つに分類してください。

## 分類カテゴリ

1. 寸法不良: 図面指示の公差に対して実測値が外れている
   例) 外径・内径・深さ寸法の公差超過、平面度・角度公差の規格外、穴ピッチずれ

2. 外観不良: 機能には影響しないが見た目の品質が劣る
   例) 加工面の線状傷・打痕、表面の変色・汚れ、塗装面の気泡

3. 機能不良: 動作・性能確認で規格を満たさない（組立起因を含む）
   例) 回転時の異音・振動、トルク/ストローク/絶縁の規格値未達、
       締付トルク不足・配線誤接続など組立起因の不具合

4. 材料不良: 素材自体の特性や状態に起因する不良
   例) 硬度未達（熱処理不良）、素材のボイド・巣、材質相違

## 判定ルール

- 組立ミスによる不具合（締付不足、配線誤接続、向き逆など）は「機能不良」に分類
- 素材起因の打痕や欠けは「材料不良」ではなく「外観不良」として扱う
- 熱処理不良による硬度未達は「材料不良」として扱う

## 分類対象

{description}

## 回答形式

以下のフォーマットで回答してください。カテゴリ名のみを出力し、余計な説明は不要です。

カテゴリ: <4つのカテゴリから1つ>
"""


def build_prompt(description: str) -> str:
    """LLMに渡すプロンプトを構築する"""
    return CLASSIFICATION_PROMPT.format(description=description)


def parse_category(response_text: str) -> str:
    """LLMの応答から カテゴリ名を抽出する

    「カテゴリ: 寸法不良」「Category: 機能不良」等の形式に対応。
    どのカテゴリ名も見つからない場合は "不明" を返す。

    Args:
        response_text: LLMの応答テキスト

    Returns:
        抽出されたカテゴリ名（VALID_CATEGORIES のいずれか、または "不明"）
    """
    # 「カテゴリ: XXX」の形式をまず試す
    match = re.search(r"(?:カテゴリ|Category)\s*[:：]\s*(\S+)", response_text)
    if match:
        candidate = match.group(1).strip()
        for cat in VALID_CATEGORIES:
            if cat in candidate:
                return cat

    # 全文から一致するカテゴリを探す
    for cat in VALID_CATEGORIES:
        if cat in response_text:
            return cat

    logger.warning(f"カテゴリ抽出失敗: {response_text[:100]}")
    return "不明"


# ────────────────────────────────────────────────────────────
# モック分類器（APIキー不要）
# ────────────────────────────────────────────────────────────

def classify_mock(description: str) -> tuple[str, str]:
    """ルールベースのモック分類器

    実運用ではLLMに投げる内容を、簡易ルールで分類する。
    動作確認・CI用。精度は低い。

    Args:
        description: 不良内容の自由記述

    Returns:
        (予測カテゴリ, ダミー応答テキスト)
    """
    text = description

    # ルール1: 寸法関連キーワード
    dimension_keywords = [
        "公差", "mm超過", "下回り", "ずれ", "平面度", "角度", "ピッチ",
        "φ", "寸法", "規格外",
    ]
    # ルール2: 外観キーワード
    appearance_keywords = ["傷", "打痕", "汚れ", "変色", "気泡", "塗装", "膨れ"]
    # ルール3: 材料キーワード
    material_keywords = ["硬度", "HRC", "SUS", "材質", "熱処理", "ボイド"]
    # ルール4: 機能キーワード（組立含む）
    function_keywords = [
        "異音", "振動", "トルク", "絶縁", "ストローク",
        "締付", "組付", "配線", "通電",
    ]

    # 判定順序: 材料 > 寸法 > 外観 > 機能 の優先で判定
    if any(kw in text for kw in material_keywords):
        predicted = "材料不良"
    elif any(kw in text for kw in dimension_keywords):
        predicted = "寸法不良"
    elif any(kw in text for kw in appearance_keywords):
        predicted = "外観不良"
    elif any(kw in text for kw in function_keywords):
        predicted = "機能不良"
    else:
        predicted = "不明"

    raw = f"[MOCK] rule-based match -> {predicted}"
    return predicted, raw


# ────────────────────────────────────────────────────────────
# Claude API 分類器
# ────────────────────────────────────────────────────────────

def classify_api(
    description: str, api_key: str, model: str = CLAUDE_MODEL,
) -> tuple[str, str]:
    """Claude API で不良内容を分類する

    Args:
        description: 不良内容
        api_key: Anthropic API キー
        model: 使用するモデルID

    Returns:
        (予測カテゴリ, 生の応答テキスト)

    Raises:
        ImportError: anthropic ライブラリが未インストール
        RuntimeError: API呼び出し失敗時
    """
    try:
        from anthropic import Anthropic
    except ImportError as e:
        raise ImportError(
            "anthropic ライブラリが必要です。pip install anthropic で入れてください"
        ) from e

    client = Anthropic(api_key=api_key)
    prompt = build_prompt(description)

    try:
        message = client.messages.create(
            model=model,
            max_tokens=100,
            messages=[{"role": "user", "content": prompt}],
        )
    except Exception as e:
        raise RuntimeError(f"Claude API呼び出し失敗: {e}") from e

    # 応答テキストを取得
    raw = ""
    for block in message.content:
        if hasattr(block, "text"):
            raw += block.text

    predicted = parse_category(raw)
    return predicted, raw


# ────────────────────────────────────────────────────────────
# 実行ループ
# ────────────────────────────────────────────────────────────

def classify_all(
    rows: list[DefectRow],
    mode: str,
    api_key: str | None = None,
) -> list[ClassifyResult]:
    """全レコードを分類する

    Args:
        rows: 分類対象の行
        mode: "mock" or "api"
        api_key: API モード時のキー（未設定時は環境変数から取得）

    Returns:
        分類結果のリスト
    """
    results: list[ClassifyResult] = []

    for i, row in enumerate(rows, 1):
        logger.info(f"[{i}/{len(rows)}] {row.id}: 分類中...")

        try:
            if mode == "mock":
                predicted, raw = classify_mock(row.description)
            elif mode == "api":
                if not api_key:
                    raise ValueError("API modeですがAPIキーが空です")
                predicted, raw = classify_api(row.description, api_key)
            else:
                raise ValueError(f"未対応 mode: {mode}")
        except Exception as e:
            logger.error(f"  分類失敗: {e}")
            predicted = "不明"
            raw = f"[ERROR] {e}"

        is_correct = predicted == row.expected_category
        mark = "✓" if is_correct else "✗"
        logger.info(
            f"  {mark} expected={row.expected_category} / predicted={predicted}"
        )

        results.append(ClassifyResult(
            id=row.id,
            description=row.description,
            expected=row.expected_category,
            predicted=predicted,
            is_correct=is_correct,
            raw_response=raw,
        ))

    return results


# ────────────────────────────────────────────────────────────
# 評価レポート
# ────────────────────────────────────────────────────────────

def print_report(results: list[ClassifyResult]) -> None:
    """正解率とカテゴリ別の成績を標準出力に表示する"""
    total = len(results)
    correct = sum(1 for r in results if r.is_correct)
    accuracy = correct / total * 100 if total > 0 else 0.0

    print("\n" + "=" * 60)
    print("  分類結果サマリー")
    print("=" * 60)
    print(f"  総件数:   {total}")
    print(f"  正解件数: {correct}")
    print(f"  正解率:   {accuracy:.1f}%")

    # カテゴリ別
    print("\n--- カテゴリ別成績 ---")
    categories: dict[str, dict[str, int]] = {}
    for r in results:
        c = r.expected
        categories.setdefault(c, {"total": 0, "correct": 0})
        categories[c]["total"] += 1
        if r.is_correct:
            categories[c]["correct"] += 1

    for cat, stats in sorted(categories.items()):
        n, k = stats["total"], stats["correct"]
        acc = k / n * 100 if n > 0 else 0.0
        print(f"  {cat:10s}: {k}/{n} ({acc:.1f}%)")

    # 誤分類の詳細
    wrong = [r for r in results if not r.is_correct]
    if wrong:
        print("\n--- 誤分類の詳細 ---")
        for r in wrong:
            print(f"  [{r.id}] {r.expected} → {r.predicted}")
            print(f"    内容: {r.description}")
    print("=" * 60)


# ────────────────────────────────────────────────────────────
# CLIエントリポイント
# ────────────────────────────────────────────────────────────

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """コマンドライン引数をパースする"""
    parser = argparse.ArgumentParser(
        description="製造業不良データのLLM分類POC",
    )
    parser.add_argument(
        "--input", "-i",
        type=Path,
        default=Path("data/sample_defects_20.csv"),
        help="入力CSVのパス",
    )
    parser.add_argument(
        "--mode", "-m",
        choices=["mock", "api"],
        default="mock",
        help="実行モード: mock=ルールベース擬似分類, api=Claude API",
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=None,
        help="結果CSVの出力パス（省略時は出力しない）",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Claude API キー（未指定時は環境変数 ANTHROPIC_API_KEY から取得）",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """メイン処理

    Returns:
        終了コード (0=成功)
    """
    args = parse_args(argv)

    logger.info(f"入力CSV: {args.input}")
    logger.info(f"実行モード: {args.mode}")

    try:
        rows = load_csv(args.input)
    except (FileNotFoundError, ValueError) as e:
        logger.error(f"CSV読み込みエラー: {e}")
        return 1

    api_key = None
    if args.mode == "api":
        api_key = args.api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        if not api_key:
            logger.error(
                "API modeですが APIキーが未設定です。"
                "環境変数 ANTHROPIC_API_KEY を設定するか --api-key で指定してください。"
            )
            return 1

    results = classify_all(rows, mode=args.mode, api_key=api_key)
    print_report(results)

    if args.output:
        save_results(results, args.output)

    return 0


if __name__ == "__main__":
    sys.exit(main())
