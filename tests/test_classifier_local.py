"""classifier_local.py（Ollama版）のテスト。

requests.post をモックしてOllamaを呼ばずに検証する。
正常系2・異常系2・境界値1の最低構成 + 補助テスト。
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import requests

from classifier_local import (
    build_local_system_prompt,
    call_ollama,
    check_ollama_alive,
    classify_one,
    extract_json,
    load_taxonomy,
)


VALID_OLLAMA_JSON = (
    '{"predicted_label": "bearing_noise", "confidence": "high", '
    '"estimated_cause": "ベアリング摩耗", "countermeasure": "交換"}'
)


def make_response(json_payload: dict, status: int = 200) -> MagicMock:
    """requests.post の戻り値をモック。"""
    resp = MagicMock()
    resp.status_code = status
    resp.json.return_value = json_payload
    resp.raise_for_status = MagicMock()
    return resp


# ────────────────────────────────────────────────────────────
# 正常系
# ────────────────────────────────────────────────────────────

def test_local_system_prompt_includes_all_labels():
    cats = load_taxonomy()
    prompt = build_local_system_prompt(cats)
    for c in cats:
        assert c["key"] in prompt


def test_classify_one_success():
    cats = load_taxonomy()
    valid = {c["key"] for c in cats}
    sys_prompt = build_local_system_prompt(cats)
    fake_resp = make_response({"response": VALID_OLLAMA_JSON})

    with patch("classifier_local.requests.post", return_value=fake_resp):
        result = classify_one("異音がする", sys_prompt, valid)

    assert result["predicted_label"] == "bearing_noise"
    assert result["confidence"] == "high"
    assert result["sub_category"] == ""  # 仕様: ローカル版は常に空


# ────────────────────────────────────────────────────────────
# 異常系
# ────────────────────────────────────────────────────────────

def test_classify_one_returns_empty_on_request_error():
    cats = load_taxonomy()
    valid = {c["key"] for c in cats}
    sys_prompt = build_local_system_prompt(cats)

    with patch("classifier_local.requests.post",
               side_effect=requests.ConnectionError("refused")):
        result = classify_one("傷", sys_prompt, valid)

    assert result["predicted_label"] == ""
    assert result["confidence"] == ""


def test_classify_one_rejects_unknown_label():
    cats = load_taxonomy()
    valid = {c["key"] for c in cats}
    sys_prompt = build_local_system_prompt(cats)
    bad_json = '{"predicted_label": "謎ラベル", "confidence": "low"}'
    fake_resp = make_response({"response": bad_json})

    with patch("classifier_local.requests.post", return_value=fake_resp):
        result = classify_one("謎症状", sys_prompt, valid)

    assert result["predicted_label"] == ""


# ────────────────────────────────────────────────────────────
# 境界値
# ────────────────────────────────────────────────────────────

def test_extract_json_no_braces_returns_none():
    assert extract_json("ただの文章") is None


# ────────────────────────────────────────────────────────────
# 補助
# ────────────────────────────────────────────────────────────

def test_check_ollama_alive_handles_connection_refused():
    with patch("classifier_local.requests.get",
               side_effect=requests.ConnectionError("refused")):
        assert check_ollama_alive() is False


def test_call_ollama_passes_correct_payload():
    fake_resp = make_response({"response": VALID_OLLAMA_JSON})
    with patch("classifier_local.requests.post", return_value=fake_resp) as mock_post:
        call_ollama("異音がする", "system text", model="gemma3:4b")

    # 呼び出し時のpayloadを検証
    _, kwargs = mock_post.call_args
    payload = kwargs["json"]
    assert payload["model"] == "gemma3:4b"
    assert payload["system"] == "system text"
    assert "異音がする" in payload["prompt"]
    assert payload["stream"] is False
