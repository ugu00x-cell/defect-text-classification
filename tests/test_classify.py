"""classify.py のテスト。

API呼び出しはMagicMockで置き換え、ロジックのみ検証する。
正常系2・異常系2・境界値1の最低構成 + 補助テストを満たす。
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.classify import (
    DEFAULT_TAXONOMY_PATH,
    ClassificationResult,
    DefectRecord,
    build_system_prompt,
    classify_batch,
    classify_defect,
    load_taxonomy,
    parse_result_json,
    taxonomy_to_prompt_block,
    validate_classification,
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


VALID_JSON_RESPONSE = (
    '{"category": "機能不良", "location": "主軸ベアリング", '
    '"severity": "高", "confidence": 0.9, '
    '"reasoning": "異音と振動は機能不良の典型症状"}'
)


# ────────────────────────────────────────────────────────────
# load_taxonomy / taxonomy_to_prompt_block
# ────────────────────────────────────────────────────────────

# 正常系1: 既定のcategories.yamlが4カテゴリで読める
def test_load_taxonomy_default_has_four_categories():
    cats = load_taxonomy()
    names = [c["name"] for c in cats]
    assert len(names) == 4
    assert {"寸法不良", "外観不良", "機能不良", "材料不良"}.issubset(set(names))


# 正常系2: few-shot有効時に例示が含まれる
def test_taxonomy_block_contains_examples_when_few_shot():
    cats = load_taxonomy()
    block = taxonomy_to_prompt_block(cats, use_few_shot=True)
    assert "例)" in block


# 異常系1: 存在しないYAMLパス
def test_load_taxonomy_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_taxonomy(tmp_path / "not_exist.yaml")


# 異常系2: 空のcategoriesは不正
def test_load_taxonomy_rejects_empty_categories(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("categories: []", encoding="utf-8")
    with pytest.raises(ValueError):
        load_taxonomy(bad)


# 境界値: few-shot無効時は例示が出ない
def test_taxonomy_block_no_examples_when_disabled():
    cats = load_taxonomy()
    block = taxonomy_to_prompt_block(cats, use_few_shot=False)
    assert "例)" not in block


# ────────────────────────────────────────────────────────────
# build_system_prompt
# ────────────────────────────────────────────────────────────

def test_system_prompt_mentions_all_categories():
    cats = load_taxonomy()
    prompt = build_system_prompt(cats, use_few_shot=False)
    for name in ("寸法不良", "外観不良", "機能不良", "材料不良"):
        assert name in prompt


# ────────────────────────────────────────────────────────────
# parse_result_json
# ────────────────────────────────────────────────────────────

def test_parse_result_json_success():
    parsed = parse_result_json(VALID_JSON_RESPONSE)
    assert parsed["category"] == "機能不良"
    assert parsed["confidence"] == 0.9


def test_parse_result_json_no_json_raises():
    with pytest.raises(ValueError):
        parse_result_json("これはプレーンテキストです、JSONなし")


def test_parse_result_json_missing_field_raises():
    incomplete = '{"category": "機能不良", "location": "主軸"}'
    with pytest.raises(ValueError, match="必須キー"):
        parse_result_json(incomplete)


# ────────────────────────────────────────────────────────────
# classify_defect（モッククライアント注入）
# ────────────────────────────────────────────────────────────

def test_classify_defect_with_mock_client():
    client = make_client_returning(VALID_JSON_RESPONSE)
    record = DefectRecord(id="TEST-1", description="主軸で異音発生")
    result = classify_defect(record, client=client)

    assert isinstance(result, ClassificationResult)
    assert result.record_id == "TEST-1"
    assert result.category == "機能不良"
    assert result.location == "主軸ベアリング"
    assert result.severity == "高"
    assert 0.0 <= result.confidence <= 1.0

    # プロンプトに description が含まれていることを確認
    call_args = client.messages.create.call_args
    assert call_args.kwargs["messages"][0]["content"] == "主軸で異音発生"


def test_classify_defect_raises_on_invalid_json():
    client = make_client_returning("モデルが説明文だけ返した")
    record = DefectRecord(id="TEST-2", description="傷あり")
    with pytest.raises(ValueError):
        classify_defect(record, client=client)


def test_classify_defect_raises_on_api_failure():
    client = MagicMock()
    client.messages.create.side_effect = Exception("network down")
    record = DefectRecord(id="TEST-3", description="打痕")
    with pytest.raises(RuntimeError, match="Claude API"):
        classify_defect(record, client=client)


# ────────────────────────────────────────────────────────────
# スケルトン関数は NotImplementedError のまま
# ────────────────────────────────────────────────────────────

def test_classify_batch_still_skeleton():
    with pytest.raises(NotImplementedError):
        classify_batch([])


def test_validate_classification_still_skeleton():
    dummy = ClassificationResult("X", "機能不良", "主軸", "中", 0.5, "")
    with pytest.raises(NotImplementedError):
        validate_classification(dummy)
