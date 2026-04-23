"""
不良内容の自動分類モジュール（フェーズ1実装）

自由記述の不良報告書から、LLM（Claude）を使って
故障モード（カテゴリ）と発生部位（ロケーション）を抽出する。

## 実装状況
- classify_defect: ✅ 実装済み（単発分類）
- classify_batch: ❌ スケルトン（フェーズ1.5予定）
- validate_classification: ❌ スケルトン（フェーズ2予定）
- calc_agreement_rate: ❌ スケルトン（フェーズ2予定）
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

logger = logging.getLogger(__name__)


# ────────────────────────────────────────────────────────────
# データ構造
# ────────────────────────────────────────────────────────────

Severity = Literal["低", "中", "高", "緊急"]

# 既定のカテゴリ定義ファイル（リポジトリ直下 data/）
DEFAULT_TAXONOMY_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "categories.yaml"
)

# 既定モデル（run_classification.py と揃える）
DEFAULT_MODEL = "claude-sonnet-4-20250514"


@dataclass
class DefectRecord:
    """不良報告の1レコード（入力データ）"""

    id: str
    description: str
    equipment: str | None = None
    reported_at: str | None = None


@dataclass
class ClassificationResult:
    """LLM 分類の結果

    Attributes:
        record_id: 対応する DefectRecord.id
        category: 故障モード（categories.yaml に定義されたもの）
        location: 発生部位（自由記述: "ベアリング", "主軸" 等）
        severity: 深刻度（"低" / "中" / "高" / "緊急"）
        confidence: LLM の信頼度 (0.0-1.0)
        reasoning: 分類根拠の短文
    """

    record_id: str
    category: str
    location: str
    severity: Severity
    confidence: float
    reasoning: str


# ────────────────────────────────────────────────────────────
# 分類体系の読み込み
# ────────────────────────────────────────────────────────────


def load_taxonomy(taxonomy_path: Path | str = DEFAULT_TAXONOMY_PATH) -> list[dict]:
    """categories.yaml を読み込んで categories リストを返す。

    Args:
        taxonomy_path: 分類体系 YAML ファイルのパス

    Returns:
        [{name, definition, examples}, ...] のリスト

    Raises:
        FileNotFoundError: ファイル未存在
        ValueError: YAML構造が想定と異なる
        ImportError: pyyaml 未インストール
    """
    try:
        import yaml
    except ImportError as e:
        raise ImportError("pyyaml が必要です: pip install pyyaml") from e

    path = Path(taxonomy_path)
    if not path.exists():
        raise FileNotFoundError(f"分類体系ファイルが見つかりません: {path}")

    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    categories = data.get("categories") if isinstance(data, dict) else None
    if not categories or not isinstance(categories, list):
        raise ValueError("categories.yaml の 'categories' キーが不正です")
    return categories


def taxonomy_to_prompt_block(categories: list[dict], use_few_shot: bool) -> str:
    """分類体系をプロンプトに埋め込む文字列に整形する。

    Args:
        categories: load_taxonomy() の戻り値
        use_few_shot: Trueなら各カテゴリに examples を2件まで添える

    Returns:
        システムプロンプト用のカテゴリ記述ブロック
    """
    lines: list[str] = []
    for i, cat in enumerate(categories, start=1):
        lines.append(f"{i}. {cat['name']}: {cat.get('definition', '')}")
        if use_few_shot and cat.get("examples"):
            # few-shot用に2件まで
            for ex in cat["examples"][:2]:
                lines.append(f"   例) {ex}")
    return "\n".join(lines)


# ────────────────────────────────────────────────────────────
# プロンプト構築 & 応答パース
# ────────────────────────────────────────────────────────────


def build_system_prompt(categories: list[dict], use_few_shot: bool) -> str:
    """分類タスク用システムプロンプトを生成する。"""
    category_names = ", ".join(c["name"] for c in categories)
    return (
        "あなたは製造業の品質管理スペシャリストです。\n"
        "入力された不良報告を下記の分類体系に従って1つに分類してください。\n\n"
        "## 分類カテゴリ\n"
        f"{taxonomy_to_prompt_block(categories, use_few_shot)}\n\n"
        "## 出力形式\n"
        "必ず次のJSONのみを返してください（前後に説明文・コードフェンス禁止）:\n"
        '{"category": "<いずれか>", "location": "<発生部位>", '
        '"severity": "<低|中|高|緊急>", "confidence": <0.0〜1.0>, '
        '"reasoning": "<分類根拠の短文>"}\n\n'
        f"categoryは必ず次のいずれか1つ: {category_names}"
    )


def parse_result_json(text: str) -> dict:
    """LLM応答から最初のJSONオブジェクトを抽出してパースする。

    Args:
        text: LLMの応答テキスト

    Returns:
        パース済みの辞書

    Raises:
        ValueError: JSONが見つからない/パース失敗/必須キー欠落
    """
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        raise ValueError(f"応答からJSONを検出できませんでした: {text[:100]}")

    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError as e:
        raise ValueError(f"JSONパース失敗: {e}") from e

    required = {"category", "location", "severity", "confidence", "reasoning"}
    missing = required - set(parsed.keys())
    if missing:
        raise ValueError(f"必須キーが不足: {missing}")
    return parsed


# ────────────────────────────────────────────────────────────
# 分類関数（実装済み）
# ────────────────────────────────────────────────────────────


def classify_defect(
    record: DefectRecord,
    model: str = DEFAULT_MODEL,
    use_few_shot: bool = True,
    taxonomy_path: Path | str = DEFAULT_TAXONOMY_PATH,
    client=None,
) -> ClassificationResult:
    """1件の不良報告を Claude で分類する。

    Args:
        record: 分類対象の不良レコード
        model: 使用するLLMモデルID（既定はsonnet-4-20250514）
        use_few_shot: Trueでカテゴリごとに例示を添える
        taxonomy_path: 分類体系YAMLのパス
        client: Anthropic クライアント（テスト時にモック注入可能）

    Returns:
        ClassificationResult: 分類結果

    Raises:
        RuntimeError: APIキー未設定時 / API呼び出し失敗時
        ValueError: 応答JSONが不正な場合
        FileNotFoundError: taxonomy_pathが存在しない場合
    """
    # 1. 分類体系を読み込む
    categories = load_taxonomy(taxonomy_path)

    # 2. クライアント取得（未指定時は環境変数から生成）
    if client is None:
        client = _build_client()

    # 3. プロンプト組み立て & API呼び出し
    system_prompt = build_system_prompt(categories, use_few_shot)
    try:
        message = client.messages.create(
            model=model,
            max_tokens=300,
            system=system_prompt,
            messages=[{"role": "user", "content": record.description}],
        )
    except Exception as e:
        raise RuntimeError(f"Claude API呼び出し失敗: {e}") from e

    # 4. 応答テキスト抽出
    raw = ""
    for block in message.content:
        if hasattr(block, "text"):
            raw += block.text

    # 5. JSONパース & 結果構築
    parsed = parse_result_json(raw)
    return ClassificationResult(
        record_id=record.id,
        category=parsed["category"],
        location=parsed["location"],
        severity=parsed["severity"],
        confidence=float(parsed["confidence"]),
        reasoning=parsed["reasoning"],
    )


def _build_client():
    """環境変数 ANTHROPIC_API_KEY から Anthropic クライアントを生成する。

    Raises:
        ImportError: anthropic未インストール
        RuntimeError: APIキー未設定
    """
    try:
        from anthropic import Anthropic
    except ImportError as e:
        raise ImportError("anthropic が必要です: pip install anthropic") from e

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY が設定されていません。"
            ".env ファイルまたはシェル環境で指定してください。"
        )
    return Anthropic(api_key=api_key)


# ────────────────────────────────────────────────────────────
# スケルトン（次フェーズ予定）
# ────────────────────────────────────────────────────────────


def classify_batch(
    records: list[DefectRecord],
    model: str = DEFAULT_MODEL,
    batch_size: int = 10,
) -> list[ClassificationResult]:
    """複数レコードを一括分類する（未実装）

    Notes:
        フェーズ1.5で実装予定。
        batch_size件ごとに単一プロンプトへ詰めて1回のAPI呼び出しで分類する。
    """
    raise NotImplementedError("フェーズ1.5で実装予定")


def validate_classification(
    result: ClassificationResult,
    taxonomy_path: str = "data/categories.yaml",
) -> bool:
    """分類結果が分類体系に従っているかを検証する（未実装）"""
    raise NotImplementedError("フェーズ2（評価基盤）で実装予定")


def calc_agreement_rate(
    predictions: list[ClassificationResult],
    ground_truths: list[ClassificationResult],
) -> dict[str, float]:
    """LLM予測と教師ラベルの一致率を算出する（未実装）"""
    raise NotImplementedError("フェーズ2（評価基盤）で実装予定")


# ────────────────────────────────────────────────────────────
# デモ実行（本番用ではなく動作確認用）
# ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    print("defect-text-classification v" + __import__("src").__version__)
    print("分類体系プレビュー:")
    for cat in load_taxonomy():
        print(f"  - {cat['name']}: {cat['definition']}")
