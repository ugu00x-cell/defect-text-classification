"""Phase2 Claude API版分類スクリプト。

- categories_v2.yaml の8カテゴリで分類
- 10件ずつバッチ処理してAPI制限を回避
- JSON出力を強制するプロンプト設計
- 失敗バッチは記録してスキップ
- 出力CSVは classifier_local.py と同じ列構成
"""
from __future__ import annotations

import csv
import json
import logging
import os
import re
from pathlib import Path
from typing import Optional

import yaml
from dotenv import load_dotenv

# ログ設定（CLAUDE.md指定フォーマット）
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("app.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

# モデルID（ユーザー指定）
MODEL_ID = "claude-opus-4-6"
BATCH_SIZE = 10

# パス
BASE_DIR = Path(__file__).resolve().parent.parent
TAXONOMY_PATH = BASE_DIR / "data" / "categories_v2.yaml"
INPUT_PATH = BASE_DIR / "data" / "defects_raw.csv"
OUTPUT_PATH = BASE_DIR / "data" / "defects_classified.csv"

# 出力列（classifier_local.py と同一にする）
OUTPUT_FIELDS = [
    "id", "date", "product_category", "defect_description", "true_label",
    "predicted_label", "confidence", "sub_category",
    "estimated_cause", "countermeasure",
]


def load_taxonomy(path: Path = TAXONOMY_PATH) -> list[dict]:
    """categories_v2.yaml を読み込んで categories リストを返す。"""
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data["categories"]


def label_keys(categories: list[dict]) -> list[str]:
    """ラベルキー一覧を返す。"""
    return [c["key"] for c in categories]


def build_system_prompt(categories: list[dict]) -> str:
    """分類タスク用のシステムプロンプトを生成する。

    Args:
        categories: load_taxonomy() の戻り値

    Returns:
        分類体系を埋め込んだシステムプロンプト
    """
    cat_lines = [
        f"- {c['key']}: {c['definition']}"
        for c in categories
    ]
    keys_csv = ", ".join(label_keys(categories))
    return (
        "あなたは製造業（工作機械）の品質管理スペシャリストです。\n"
        "与えられた初期不良の一覧を、下記の分類体系に従って1件ずつ分類してください。\n\n"
        "【分類体系】\n" + "\n".join(cat_lines) + "\n\n"
        "各入力に対して以下のJSONを返してください。\n"
        "- predicted_label: 上記キーのいずれか1つ\n"
        "- confidence: high / medium / low\n"
        "- sub_category: より細かい分類（例: 外輪摩耗 / 内輪摩耗 等）\n"
        "- estimated_cause: 推定原因を1行で\n"
        "- countermeasure: 対策案を1行で\n\n"
        "応答は以下のJSON形式のみとし、前後に説明文を付けないでください:\n"
        '{"results": [{"id": 1, "predicted_label": "...", "confidence": "...", '
        '"sub_category": "...", "estimated_cause": "...", "countermeasure": "..."}, ...]}\n'
        f"predicted_labelは必ず次のいずれか: {keys_csv}"
    )


def build_user_message(batch: list[dict]) -> str:
    """バッチ分の入力をユーザーメッセージに整形する。"""
    inputs = [
        {"id": int(row["id"]), "defect_description": row["defect_description"]}
        for row in batch
    ]
    return "以下の不良内容を分類してください:\n" + json.dumps(inputs, ensure_ascii=False)


def extract_json(text: str) -> Optional[dict]:
    """LLM応答から最初のJSONオブジェクトを取り出す。

    Args:
        text: LLMの応答テキスト

    Returns:
        パース済みの辞書。抽出/パース失敗時はNone
    """
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def classify_batch(client, batch: list[dict], system_prompt: str) -> list[dict]:
    """10件以下のバッチをClaude APIで分類する。

    Args:
        client: Anthropicクライアント
        batch: id/defect_description を持つ辞書のリスト
        system_prompt: システムプロンプト

    Returns:
        分類結果の辞書リスト。失敗時は空リスト
    """
    try:
        response = client.messages.create(
            model=MODEL_ID,
            max_tokens=2000,
            system=system_prompt,
            messages=[{"role": "user", "content": build_user_message(batch)}],
        )
    except Exception as e:
        logger.warning("API呼び出し失敗: %s（batch先頭id=%s）", e, batch[0]["id"])
        return []

    if not response.content:
        logger.warning("空の応答（batch先頭id=%s）", batch[0]["id"])
        return []

    parsed = extract_json(response.content[0].text)
    if not parsed or "results" not in parsed:
        logger.warning("JSONパース失敗（batch先頭id=%s）", batch[0]["id"])
        return []
    return parsed["results"]


def merge_predictions(
    rows: list[dict], predictions: list[dict], valid_labels: set[str]
) -> list[dict]:
    """入力行とLLM予測結果をidで結合する。未知ラベルは空文字フォールバック。"""
    pred_by_id = {int(p.get("id", -1)): p for p in predictions}
    merged: list[dict] = []
    for row in rows:
        pred = pred_by_id.get(int(row["id"]), {})
        predicted_label = pred.get("predicted_label", "")
        if predicted_label and predicted_label not in valid_labels:
            logger.warning("未知ラベル '%s' を空にフォールバック（id=%s）",
                           predicted_label, row["id"])
            predicted_label = ""
        merged.append({
            **row,
            "predicted_label": predicted_label,
            "confidence": pred.get("confidence", ""),
            "sub_category": pred.get("sub_category", ""),
            "estimated_cause": pred.get("estimated_cause", ""),
            "countermeasure": pred.get("countermeasure", ""),
        })
    return merged


def read_rows(input_path: Path) -> list[dict]:
    """入力CSVを読み込む。"""
    if not input_path.exists():
        raise FileNotFoundError(f"入力ファイルが見つかりません: {input_path}")
    with input_path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_rows(rows: list[dict], output_path: Path) -> None:
    """分類結果CSVを書き出す。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def get_client():
    """環境変数からAPIキーを読んでAnthropicクライアントを返す。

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
        raise RuntimeError("ANTHROPIC_API_KEY が設定されていません。.envを確認してください。")
    return Anthropic(api_key=api_key)


def run_classification(
    rows: list[dict], categories: list[dict], client=None
) -> list[dict]:
    """全行をバッチ分類して結果リストを返す。

    Args:
        rows: 入力行リスト
        categories: 分類体系
        client: テスト時のモック注入用

    Returns:
        merge_predictions 済みの結果リスト
    """
    if client is None:
        client = get_client()

    system_prompt = build_system_prompt(categories)
    valid_labels = set(label_keys(categories))
    all_predictions: list[dict] = []

    for start in range(0, len(rows), BATCH_SIZE):
        batch = rows[start:start + BATCH_SIZE]
        logger.info("バッチ %d-%d を分類中", start + 1, start + len(batch))
        all_predictions.extend(classify_batch(client, batch, system_prompt))

    return merge_predictions(rows, all_predictions, valid_labels)


def main() -> None:
    """CLIエントリポイント。"""
    load_dotenv()
    rows = read_rows(INPUT_PATH)
    logger.info("入力%d件を読み込みました", len(rows))

    categories = load_taxonomy()
    merged = run_classification(rows, categories)
    write_rows(merged, OUTPUT_PATH)
    logger.info("分類完了: %s", OUTPUT_PATH)


if __name__ == "__main__":
    main()
