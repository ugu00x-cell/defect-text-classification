"""
不良内容の自動分類モジュール（スケルトン）

自由記述の不良報告書から、LLM（Claude / GPT）を使って
故障モード（カテゴリ）と発生部位（ロケーション）を抽出する。

本モジュールは現在スケルトンのみで、実装は未着手である。
インターフェース（関数シグネチャと docstring）を先に確定し、
フェーズ1（プロンプトエンジニアリング）で段階的に実装していく。
"""

from dataclasses import dataclass
from typing import Literal


# ────────────────────────────────────────────────────────────
# データ構造
# ────────────────────────────────────────────────────────────

Severity = Literal["低", "中", "高", "緊急"]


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
        category: 故障モード（例: "異音", "振動異常", "外観不良"）
        location: 発生部位（例: "ベアリング", "主軸", "チャック"）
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
# 分類関数（スケルトン）
# ────────────────────────────────────────────────────────────


def classify_defect(
    record: DefectRecord,
    model: str = "claude-sonnet-4",
    use_few_shot: bool = True,
) -> ClassificationResult:
    """1件の不良報告を LLM で分類する（未実装）

    Args:
        record: 分類対象の不良レコード
        model: 使用する LLM モデル名
            例: "claude-sonnet-4", "claude-opus-4", "gpt-4o", "gpt-4.1"
        use_few_shot: True の場合、プロンプトに数例の分類例を追加する

    Returns:
        ClassificationResult: 分類結果

    Raises:
        NotImplementedError: 現在スケルトンのため未実装
        ValueError: LLM の出力 JSON がスキーマに従っていない場合

    Notes:
        フェーズ1で以下の順に実装予定:
        1. label_taxonomy.yaml から分類体系を読み込む
        2. prompt_templates.py でプロンプトを構築
        3. Anthropic / OpenAI SDK で LLM を呼び出す
        4. validator.py で出力 JSON の妥当性を検証
        5. ClassificationResult に変換して返す
    """
    raise NotImplementedError(
        "フェーズ1（プロンプトエンジニアリング）で実装予定"
    )


def classify_batch(
    records: list[DefectRecord],
    model: str = "claude-sonnet-4",
    batch_size: int = 10,
) -> list[ClassificationResult]:
    """複数レコードを一括分類する（未実装）

    Args:
        records: 分類対象のレコードリスト
        model: 使用する LLM モデル名
        batch_size: 1度のAPIリクエストで送るレコード数（並列化時の単位）

    Returns:
        各レコードの分類結果リスト（入力と同じ順序）

    Notes:
        - batch_size > 1 の場合、プロンプト内で複数レコードをまとめて投げる
        - レート制限対策として指数バックオフでリトライ
    """
    raise NotImplementedError(
        "フェーズ1（プロンプトエンジニアリング）で実装予定"
    )


def validate_classification(
    result: ClassificationResult,
    taxonomy_path: str = "data/label_taxonomy.yaml",
) -> bool:
    """分類結果が定義済みの分類体系に従っているかを検証する（未実装）

    Args:
        result: 検証対象の分類結果
        taxonomy_path: 分類体系 YAML ファイルのパス

    Returns:
        True: 妥当 / False: 不整合あり

    Notes:
        - category が taxonomy に定義されたものか
        - location が equipment と整合しているか
        - severity が Literal["低", "中", "高", "緊急"] のいずれかか
    """
    raise NotImplementedError(
        "フェーズ2（評価基盤）で実装予定"
    )


def calc_agreement_rate(
    predictions: list[ClassificationResult],
    ground_truths: list[ClassificationResult],
) -> dict[str, float]:
    """LLM 予測と教師ラベルの一致率を算出する（未実装）

    Args:
        predictions: LLM による予測結果
        ground_truths: 人間がラベル付けした正解

    Returns:
        一致率の辞書:
        - category_accuracy: カテゴリの完全一致率
        - location_accuracy: 部位の完全一致率
        - cohen_kappa: カッパ係数（偶然一致を除いた一致率）

    Notes:
        - 人間同士の一致率（ラベラー間 kappa）をベースラインとする
        - LLM-人間の kappa がラベラー間と同等以上なら実用レベル
    """
    raise NotImplementedError(
        "フェーズ2（評価基盤）で実装予定"
    )


# ────────────────────────────────────────────────────────────
# スクリプトとして実行された場合のデモ
# ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("defect-text-classification (スケルトン)")
    print(f"バージョン: {__import__('src').__version__}")
    print("実装はフェーズ1以降で段階的に進めます。")
    print()
    print("合成データ確認:")
    print("  python -c \"import csv; "
          "[print(row) for row in csv.DictReader(open('data/sample_defects.csv'))]\"")
