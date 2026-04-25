"""compare.py の集計関数のテスト。

API/Ollamaを呼ばないsummary系関数のみを対象とする
（prompt-eval, benchmark は実API呼び出しが必須なのでスキップ）。
正常系2・異常系2・境界値1の最低構成 + 補助テスト。
"""
from __future__ import annotations

import pytest

from compare import (
    compute_accuracy,
    disagreements,
    per_label_accuracy,
    wobble_accuracy,
)


def make_row(
    id_: str, true_label: str, predicted_label: str = "",
    description: str = "",
) -> dict:
    """テスト用にrowを作る簡易ファクトリ。"""
    return {
        "id": id_,
        "defect_description": description,
        "true_label": true_label,
        "predicted_label": predicted_label,
    }


# ────────────────────────────────────────────────────────────
# 正常系
# ────────────────────────────────────────────────────────────

def test_compute_accuracy_all_correct():
    rows = [
        make_row("1", "bearing_noise", "bearing_noise"),
        make_row("2", "surface_rust", "surface_rust"),
    ]
    correct, total, rate = compute_accuracy(rows)
    assert correct == 2
    assert total == 2
    assert rate == 1.0


def test_per_label_accuracy_groups_correctly():
    rows = [
        make_row("1", "bearing_noise", "bearing_noise"),
        make_row("2", "bearing_noise", "motion_alarm"),
        make_row("3", "surface_rust", "surface_rust"),
    ]
    by_label = per_label_accuracy(rows)
    assert by_label["bearing_noise"] == (1, 2, 0.5)
    assert by_label["surface_rust"] == (1, 1, 1.0)


# ────────────────────────────────────────────────────────────
# 異常系
# ────────────────────────────────────────────────────────────

def test_compute_accuracy_skips_empty_predictions():
    rows = [
        make_row("1", "bearing_noise", ""),
        make_row("2", "bearing_noise", "bearing_noise"),
    ]
    correct, total, rate = compute_accuracy(rows)
    assert correct == 1
    assert total == 1


def test_compute_accuracy_all_empty_returns_zero():
    rows = [make_row("1", "bearing_noise", "")]
    correct, total, rate = compute_accuracy(rows)
    assert (correct, total, rate) == (0, 0, 0.0)


# ────────────────────────────────────────────────────────────
# 境界値
# ────────────────────────────────────────────────────────────

def test_compute_accuracy_empty_list():
    assert compute_accuracy([]) == (0, 0, 0.0)


# ────────────────────────────────────────────────────────────
# 補助
# ────────────────────────────────────────────────────────────

def test_disagreements_finds_differences():
    claude = [
        make_row("1", "bearing_noise", "bearing_noise"),
        make_row("2", "surface_rust", "surface_rust"),
    ]
    local = [
        make_row("1", "bearing_noise", "motion_alarm"),
        make_row("2", "surface_rust", "surface_rust"),
    ]
    diffs = disagreements(claude, local)
    assert len(diffs) == 1
    assert diffs[0]["id"] == "1"
    assert diffs[0]["claude_pred"] == "bearing_noise"
    assert diffs[0]["local_pred"] == "motion_alarm"


def test_wobble_accuracy_picks_only_target_phrases():
    rows = [
        # 揺れ表現マッチ・正解
        make_row("1", "bearing_noise", "bearing_noise", "異音がする"),
        # 揺れ表現マッチ・不正解
        make_row("2", "bearing_noise", "motion_alarm", "ガタガタ音"),
        # 揺れ表現マッチしない（無関係行）
        make_row("3", "surface_rust", "surface_rust", "錆が出ている"),
    ]
    correct, total, rate = wobble_accuracy(rows)
    assert total == 2  # 揺れ表現マッチ2件
    assert correct == 1
    assert rate == 0.5


def test_disagreements_skips_when_either_empty():
    claude = [make_row("1", "bearing_noise", "")]
    local = [make_row("1", "bearing_noise", "motion_alarm")]
    # claude側が空なので食い違いとしてカウントしない
    assert disagreements(claude, local) == []
