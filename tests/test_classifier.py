"""classifier.py（Claude API版）のテスト。

API呼び出しはMagicMockで置き換え、ロジックのみ検証する。
正常系2・異常系2・境界値1の最低構成 + 補助テスト。
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from classifier import (
    build_system_prompt,
    build_user_message,
    classify_batch,
    extract_json,
    label_keys,
    load_taxonomy,
    merge_predictions,
    run_classification,
)


# ────────────────────────────────────────────────────────────
# ヘルパー
# ────────────────────────────────────────────────────────────

def make_client_returning(raw_text: str) -> MagicMock:
    """指定テキストを返すように仕込んだ Anthropic クライアントのモック。"""
    mock_client = MagicMock()
    text_block = SimpleNamespace(text=raw_text)
    response = SimpleNamespace(content=[text_block])
    mock_client.messages.create.return_value = response
    return mock_client


VALID_BATCH_RESPONSE = (
    '{"results": ['
    '{"id": 1, "predicted_label": "bearing_noise", "confidence": "high", '
    '"sub_category": "外輪摩耗", "estimated_cause": "外輪疲労", '
    '"countermeasure": "ベアリング交換"}'
    "]}"
)


# ────────────────────────────────────────────────────────────
# 正常系
# ────────────────────────────────────────────────────────────

def test_load_taxonomy_returns_eight_categories():
    cats = load_taxonomy()
    assert len(cats) == 8
    keys = label_keys(cats)
    assert "bearing_noise" in keys
    assert "thermal_displacement" in keys


def test_system_prompt_contains_all_labels():
    cats = load_taxonomy()
    prompt = build_system_prompt(cats)
    for k in label_keys(cats):
        assert k in prompt


# ────────────────────────────────────────────────────────────
# 異常系
# ────────────────────────────────────────────────────────────

def test_extract_json_invalid_returns_none():
    assert extract_json("普通のテキスト") is None
    assert extract_json('{"results": [invalid}') is None


def test_classify_batch_handles_api_error():
    client = MagicMock()
    client.messages.create.side_effect = Exception("network down")
    result = classify_batch(
        client, [{"id": "1", "defect_description": "異音"}],
        system_prompt="dummy",
    )
    assert result == []


# ────────────────────────────────────────────────────────────
# 境界値
# ────────────────────────────────────────────────────────────

def test_merge_predictions_empty_predictions_fills_blank():
    rows = [{
        "id": "1", "date": "2024-01-01", "product_category": "研削盤",
        "defect_description": "傷", "true_label": "assembly_scratch",
    }]
    merged = merge_predictions(rows, [], valid_labels={"assembly_scratch"})
    assert merged[0]["predicted_label"] == ""
    assert merged[0]["confidence"] == ""


# ────────────────────────────────────────────────────────────
# 補助
# ────────────────────────────────────────────────────────────

def test_user_message_contains_inputs():
    msg = build_user_message([{"id": "5", "defect_description": "カラカラ音"}])
    assert "カラカラ音" in msg
    assert '"id": 5' in msg


def test_merge_predictions_rejects_unknown_label():
    rows = [{
        "id": "1", "date": "2024-01-01", "product_category": "マシニングセンタ",
        "defect_description": "異音", "true_label": "bearing_noise",
    }]
    preds = [{
        "id": 1, "predicted_label": "存在しないラベル", "confidence": "high",
        "sub_category": "", "estimated_cause": "", "countermeasure": "",
    }]
    merged = merge_predictions(rows, preds, valid_labels={"bearing_noise"})
    assert merged[0]["predicted_label"] == ""


def test_run_classification_with_mock_client():
    """E2E: モッククライアントで全パイプラインが回る。"""
    client = make_client_returning(VALID_BATCH_RESPONSE)
    rows = [{
        "id": "1", "date": "2024-01-01", "product_category": "マシニングセンタ",
        "defect_description": "異音", "true_label": "bearing_noise",
    }]
    cats = load_taxonomy()
    merged = run_classification(rows, cats, client=client)
    assert merged[0]["predicted_label"] == "bearing_noise"
    assert merged[0]["confidence"] == "high"
