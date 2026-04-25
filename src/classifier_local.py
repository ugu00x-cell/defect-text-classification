"""Phase2 ローカルLLM版分類スクリプト（Ollama + gemma3:4b）。

- classifier.py と同じ列構成のCSVを出力（compare.pyで突合可能）
- 1件ずつ処理（Ollamaが小規模モデルなのでバッチ非対応）
- タイムアウト30秒
- tqdmでプログレス表示
- Ollama未起動時はわかりやすいエラーで停止
"""
from __future__ import annotations

import csv
import json
import logging
import re
import time
from pathlib import Path
from typing import Optional

import requests
import yaml
from tqdm import tqdm

from classifier import (
    OUTPUT_FIELDS,
    label_keys,
    read_rows,
    write_rows,
)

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

# Ollama設定
OLLAMA_ENDPOINT = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "gemma3:4b"
OLLAMA_TIMEOUT = 30  # 秒

# パス
BASE_DIR = Path(__file__).resolve().parent.parent
TAXONOMY_PATH = BASE_DIR / "data" / "categories_v2.yaml"
INPUT_PATH = BASE_DIR / "data" / "defects_raw.csv"
OUTPUT_PATH = BASE_DIR / "data" / "defects_classified_local.csv"


def load_taxonomy(path: Path = TAXONOMY_PATH) -> list[dict]:
    """categories_v2.yaml を読み込む。"""
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)["categories"]


def build_local_system_prompt(categories: list[dict]) -> str:
    """ローカルLLM向けシステムプロンプト（仕様書準拠・sub_category 無し）。"""
    lines = [f"{c['key']}：{c['definition']}" for c in categories]
    return (
        "あなたは製造業の品質管理の専門家です。\n"
        "以下の分類体系に従って、不良内容を分類してください。\n"
        "分類体系：\n\n" + "\n".join(lines) + "\n\n"
        "出力はJSON形式のみで返してください。\n"
        "{\n"
        '  "predicted_label": "ラベル名",\n'
        '  "confidence": "high/medium/low",\n'
        '  "estimated_cause": "推定原因（1行）",\n'
        '  "countermeasure": "対策案（1行）"\n'
        "}"
    )


def check_ollama_alive() -> bool:
    """Ollamaサーバが起動中かチェックする。"""
    try:
        # /api/tags はOllama標準のヘルスチェック相当
        resp = requests.get("http://localhost:11434/api/tags", timeout=3)
        return resp.status_code == 200
    except requests.RequestException:
        return False


def extract_json(text: str) -> Optional[dict]:
    """応答テキストから最初のJSONオブジェクトを取り出す。"""
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def call_ollama(
    description: str, system_prompt: str,
    endpoint: str = OLLAMA_ENDPOINT, model: str = OLLAMA_MODEL,
    timeout: int = OLLAMA_TIMEOUT,
) -> str:
    """Ollamaを呼び出して生のレスポンステキストを返す。

    Args:
        description: 不良内容
        system_prompt: システムプロンプト
        endpoint: Ollama /api/generate のURL
        model: モデル名
        timeout: タイムアウト秒数

    Returns:
        Ollama応答の "response" フィールド

    Raises:
        requests.RequestException: 通信失敗
        TimeoutError: タイムアウト
    """
    payload = {
        "model": model,
        "system": system_prompt,
        "prompt": f"分類対象: {description}",
        "stream": False,
        "options": {"temperature": 0.1},
    }
    response = requests.post(endpoint, json=payload, timeout=timeout)
    response.raise_for_status()
    return response.json().get("response", "")


def classify_one(
    description: str, system_prompt: str, valid_labels: set[str],
) -> dict:
    """単一行を分類して結果dictを返す。失敗時は空文字埋めで返す。

    Args:
        description: 不良内容
        system_prompt: システムプロンプト
        valid_labels: 有効ラベル集合（フォールバック用）

    Returns:
        {predicted_label, confidence, sub_category, estimated_cause,
         countermeasure} を持つ辞書
    """
    empty = {
        "predicted_label": "", "confidence": "", "sub_category": "",
        "estimated_cause": "", "countermeasure": "",
    }
    try:
        raw = call_ollama(description, system_prompt)
    except requests.RequestException as e:
        logger.warning("Ollama呼び出し失敗: %s", e)
        return empty

    parsed = extract_json(raw)
    if not parsed:
        logger.warning("JSONパース失敗: %s", raw[:80])
        return empty

    predicted = parsed.get("predicted_label", "")
    if predicted and predicted not in valid_labels:
        logger.warning("未知ラベル '%s' を空にフォールバック", predicted)
        predicted = ""

    return {
        "predicted_label": predicted,
        "confidence": parsed.get("confidence", ""),
        # ローカル仕様書では sub_category は無いので常に空
        "sub_category": "",
        "estimated_cause": parsed.get("estimated_cause", ""),
        "countermeasure": parsed.get("countermeasure", ""),
    }


def run_classification_local(
    rows: list[dict], categories: list[dict],
) -> tuple[list[dict], float]:
    """全行を1件ずつ分類して結果リストと経過時間を返す。

    Args:
        rows: 入力行リスト
        categories: 分類体系

    Returns:
        (出力行リスト, 経過秒数)
    """
    system_prompt = build_local_system_prompt(categories)
    valid_labels = set(label_keys(categories))

    start_time = time.perf_counter()
    results: list[dict] = []
    for row in tqdm(rows, desc="local-llm classify", unit="row"):
        pred = classify_one(row["defect_description"], system_prompt, valid_labels)
        results.append({**row, **pred})
    elapsed = time.perf_counter() - start_time

    logger.info("ローカルLLM分類完了: %d件 / %.1f秒 (%.2f秒/件)",
                len(rows), elapsed, elapsed / max(len(rows), 1))
    return results, elapsed


def main() -> None:
    """CLIエントリポイント。"""
    if not check_ollama_alive():
        logger.error(
            "Ollamaサーバに接続できません。`ollama serve` で起動し、"
            "`ollama pull %s` でモデルを取得してから再実行してください。",
            OLLAMA_MODEL,
        )
        raise SystemExit(1)

    rows = read_rows(INPUT_PATH)
    logger.info("入力%d件を読み込みました", len(rows))

    categories = load_taxonomy()
    results, elapsed = run_classification_local(rows, categories)
    write_rows(results, OUTPUT_PATH)
    logger.info("出力: %s（合計%.1f秒）", OUTPUT_PATH, elapsed)


if __name__ == "__main__":
    main()
