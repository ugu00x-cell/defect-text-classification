"""Phase2 用 合成データ100件を生成して data/defects_raw.csv に保存する。

- categories_v2.yaml の examples を流用してフレーズの揺れを再現
- 固定seedで再現性を確保
- 2024年内のランダム日付、3つの製品カテゴリ、連番idを付与
"""
from __future__ import annotations

import csv
import logging
import random
from datetime import date, timedelta
from pathlib import Path

import yaml

# ログ設定（CLAUDE.md指定フォーマット）
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# 生成件数と再現性用seed
TOTAL_SAMPLES = 100
RANDOM_SEED = 42

# パス
BASE_DIR = Path(__file__).resolve().parent.parent
TAXONOMY_PATH = BASE_DIR / "data" / "categories_v2.yaml"
OUTPUT_PATH = BASE_DIR / "data" / "defects_raw.csv"

# 製品カテゴリ
PRODUCT_CATEGORIES: list[str] = [
    "マシニングセンタ",
    "放電加工機",
    "研削盤",
]


def load_phrases(taxonomy_path: Path) -> dict[str, list[str]]:
    """categories_v2.yaml を読み込んで {label_key: [phrase, ...]} を返す。

    Args:
        taxonomy_path: カテゴリ定義YAMLのパス

    Returns:
        ラベルキー → フレーズリストの辞書

    Raises:
        FileNotFoundError: ファイル未存在
        ValueError: 構造不正
    """
    if not taxonomy_path.exists():
        raise FileNotFoundError(f"分類体系ファイルが見つかりません: {taxonomy_path}")

    with taxonomy_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    cats = data.get("categories") if isinstance(data, dict) else None
    if not cats:
        raise ValueError("categories_v2.yaml の構造が不正です")

    return {c["key"]: list(c["examples"]) for c in cats if c.get("examples")}


def random_date_in_2024(rng: random.Random) -> date:
    """2024年内のランダムな日付を返す（うるう年なので366日）。"""
    start = date(2024, 1, 1)
    return start + timedelta(days=rng.randrange(366))


def build_samples(
    total: int, seed: int, phrases: dict[str, list[str]]
) -> list[dict]:
    """指定件数の合成データを生成する。

    各ラベルからほぼ均等にサンプリングし、端数はランダム配分。

    Args:
        total: 生成件数
        seed: 乱数シード
        phrases: ラベルキー → フレーズリスト

    Returns:
        id/date/product_category/defect_description/true_label を持つ辞書のリスト
    """
    rng = random.Random(seed)
    labels = list(phrases.keys())
    base = total // len(labels)
    remainder = total % len(labels)
    counts = {lbl: base for lbl in labels}
    # 端数はランダムなラベルに上乗せ
    for extra_label in rng.sample(labels, remainder):
        counts[extra_label] += 1

    samples: list[dict] = []
    for label, count in counts.items():
        for _ in range(count):
            samples.append({
                "defect_description": rng.choice(phrases[label]),
                "true_label": label,
            })

    # シャッフルしてからid/日付/製品カテゴリを付与
    rng.shuffle(samples)
    for i, sample in enumerate(samples, start=1):
        sample["id"] = i
        sample["date"] = random_date_in_2024(rng).isoformat()
        sample["product_category"] = rng.choice(PRODUCT_CATEGORIES)
    return samples


def write_csv(samples: list[dict], output_path: Path) -> None:
    """生成したサンプルをCSVに書き出す。

    Args:
        samples: サンプルの辞書リスト
        output_path: 出力先パス

    Raises:
        OSError: ディレクトリ作成・書き込みに失敗した場合
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["id", "date", "product_category",
                        "defect_description", "true_label"],
        )
        writer.writeheader()
        writer.writerows(samples)


def main() -> None:
    """合成データを生成してCSVに保存する。"""
    logger.info("合成データ%d件の生成を開始", TOTAL_SAMPLES)
    phrases = load_phrases(TAXONOMY_PATH)
    samples = build_samples(TOTAL_SAMPLES, RANDOM_SEED, phrases)
    write_csv(samples, OUTPUT_PATH)
    logger.info("生成完了: %s", OUTPUT_PATH)


if __name__ == "__main__":
    main()
