# Defect Text Classification

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![LLM](https://img.shields.io/badge/LLM-Claude%2FGPT-purple.svg)](https://www.anthropic.com/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Phase1--Implemented-brightgreen.svg)]()

> **製造業15年の現場経験 × LLMによる不良報告書の自動分類フレームワーク**

品質管理の現場で日々書かれる**不良内容（自由記述）**を、**故障モード別に自動分類する**フレームワークです。

> ✅ **フェーズ1（プロンプトエンジニアリング）実装済み** — `classify_defect()` 単発分類関数が動作します。合成データ（20件・10件）と CLI 実行スクリプトも同梱。次フェーズでバッチ処理・バリデーション・カッパ係数評価を追加予定。

---

## 概要

### 背景

品質管理の現場には、**自由記述で書かれた不良報告書**が大量に蓄積されています。
- 「ベアリング部から異音」
- 「加工面に傷あり」
- 「チャッキング時にワークが動く」

これらは書き手によって表現がバラバラで、データベースに単に保存するだけでは**集計・分析に使えない**のが実情です。
「なぜなぜ分析」を回すには、まず**故障モード別に分類する**必要があります。

### 解決アプローチ

LLM（Claude / GPT）を使って自由記述から**故障モード（カテゴリ）** と**部位（発生箇所）** を自動抽出し、
構造化データとして集計可能にします。

```
入力: "ベアリング部から異音が発生し加工精度低下"
         ↓ LLM分類
出力: { category: "機能不良", location: "ベアリング", severity: "中", confidence: 0.92 }
```

### このリポジトリの位置付け

本リポジトリは、**製造業データ異常検知・分類フレームワーク**の自然言語データ編（第二弾）です。

| 系統 | リポジトリ | 対象 | 状態 |
|---|---|---|---|
| 数値データ系 | [`manufacturing-ai-toolkit`](https://github.com/ugu00x-cell/manufacturing-ai-toolkit) | 振動・音響・加工条件 | ✅ 公開中 |
| CWRU/NASA ベアリング | [`bearing-anomaly-detection`](https://github.com/ugu00x-cell/bearing-anomaly-detection) | 入門→実稼働の構成 | ✅ 公開中 |
| 予知保全API | [`predictive-maintenance-api`](https://github.com/ugu00x-cell/predictive-maintenance-api) | FastAPI基盤 | ✅ 公開中 |
| **自然言語データ系（本リポジトリ）** | `defect-text-classification` | 不良報告書のLLM分類 | ✅ フェーズ1実装済み |

---

## 技術構成

```
defect-text-classification/
├── README.md                       # 本ファイル
├── LICENSE (MIT)
├── requirements.txt
├── .env.example                    # APIキー雛形
├── .gitignore
│
├── src/
│   ├── __init__.py
│   ├── classify.py                 # ✅ classify_defect(): 単発分類
│   │                                #    load_taxonomy / build_system_prompt
│   │                                #    parse_result_json
│   │                                # 🗓 classify_batch / validate_* / kappa は次フェーズ
│   └── run_classification.py       # ✅ CLI: CSV一括処理（mock / api）
│
├── data/
│   ├── categories.yaml             # ✅ 4カテゴリ分類体系
│   ├── sample_defects.csv          # ✅ 合成データ10件（category + location 2軸）
│   └── sample_defects_20.csv       # ✅ 合成データ20件（4カテゴリ）
│
├── results/
│   └── mock_result.csv             # モック実行のサンプル出力
│
└── tests/
    └── test_classify.py            # ✅ 14テスト（正常系・異常系・モック注入）
```

### 設計思想（両リポジトリ共通）

本リポジトリは、数値データ異常検知とセットで「一貫した設計思想」で進めます。

1. **分類体系の設計** — ラベルは現場知識と密結合
   - 「異音」と「振動異常」は現場では区別するが、データサイエンス的には同じ特徴量を見ている
   - この区別を LLM に明示的に教える設計が鍵
2. **教師データとの一致率検証** — モデル精度よりラベル品質の可視化が先
   - 人間の品質管理担当者2名にラベル付けさせ、カッパ係数で一致率を測る
   - 人間同士の一致率 >= LLM-人間の一致率 が目標
3. **再発防止への接続** — 検知で終わらず、原因分析と対策まで繋ぐ
   - 分類するだけでなく、**同一故障モードの過去事例を類似度検索**して提示

---

## クイックスタート

```bash
git clone https://github.com/ugu00x-cell/defect-text-classification.git
cd defect-text-classification

# 依存インストール
pip install -r requirements.txt

# APIキーを設定（.env またはシェル環境変数）
cp .env.example .env
# .env を開いて ANTHROPIC_API_KEY=sk-ant-... を記入
```

### 使い方1: Python API（`classify_defect` 単発呼び出し）

```python
from src.classify import DefectRecord, classify_defect

record = DefectRecord(
    id="DEF-101",
    description="主軸ベアリング部から周期的な異音が発生し加工面精度が低下した",
)

result = classify_defect(record)
print(result.category)    # "機能不良"
print(result.location)    # "主軸ベアリング"
print(result.severity)    # "中"
print(result.confidence)  # 0.92
print(result.reasoning)   # "異音と加工面精度低下は機能起因の典型症状"
```

### 使い方2: CLIでCSV一括処理

#### モード1: モック実行（APIキー不要・動作確認用）

```bash
python -m src.run_classification --input data/sample_defects_20.csv --mode mock
```

#### モード2: Claude API 実行（本番）

```bash
python -m src.run_classification --input data/sample_defects_20.csv --mode api
```

#### モード3: 結果をCSV出力

```bash
python -m src.run_classification \
    --input data/sample_defects_20.csv \
    --mode api \
    --output results/classification_result.csv
```

### 使い方3: テスト

```bash
pytest tests/ -v
```

現在 **14テストPASS**。API呼び出しは `MagicMock` で置き換えられているため、APIキーなしで全テストが走ります。

---

## 出力例（モック実行）

```
============================================================
  分類結果サマリー
============================================================
  総件数:   20
  正解件数: 20
  正解率:   100.0%

--- カテゴリ別成績 ---
  外観不良    : 5/5 (100.0%)
  寸法不良    : 6/6 (100.0%)
  材料不良    : 2/2 (100.0%)
  機能不良    : 7/7 (100.0%)
============================================================
```

> モック実行は合成データにチューニングされたルールベースのため100%。
> Claude APIでの本番POC結果は別途記録する。

---

## 分類カテゴリ（POC版・4カテゴリ）

| # | カテゴリ | 定義 | 例 |
|---|---|---|---|
| 1 | **寸法不良** | 図面指示の公差に対して実測値が外れている | 外径・内径の公差超過、平面度規格外 |
| 2 | **外観不良** | 機能には影響しないが見た目の品質が劣る | 加工面の線状傷、塗装気泡 |
| 3 | **機能不良** | 動作・性能確認で規格を満たさない | 異音、トルク未達、組立不良（統合） |
| 4 | **材料不良** | 素材自体の特性や状態に起因する不良 | 硬度未達、材質相違 |

詳細定義は [`data/categories.yaml`](data/categories.yaml) 参照。

設計方針: 「原因種別」ではなく「**現象種別**」で切る（LLM分類しやすいため）。

---

## 合成データ

実機のインシデントを模した合成データが2セット付属しています。
個人情報・顧客名・社内プロジェクト名は一切含まれていません。

### POCメイン用 (`data/sample_defects_20.csv`)

4カテゴリ分類POC用の20件データ。カラム:

| カラム | 説明 |
|---|---|
| `id` | 通し番号（DEF-001 〜 DEF-020） |
| `inspection_date` | 検査日 |
| `product_model` | 型番の汎用名（MDL-A 〜 MDL-E） |
| `description` | 不良内容（自由記述） |
| `expected_category` | 正解ラベル（4カテゴリのいずれか） |

カテゴリ分布: 寸法不良6 / 外観不良5 / 機能不良7 / 材料不良2

### 拡張用 (`data/sample_defects.csv`)

より詳細な分類（category + location）の実験用10件データ。次フェーズでの location 分類に使用予定。

---

## 実装ロードマップ

### ✅ フェーズ1: プロンプトエンジニアリング（完了）
- [x] 分類体系 (`categories.yaml`) の作成
- [x] プロンプトテンプレートの設計（few-shot あり/なし 切替可能）
- [x] Claude API 呼び出し実装（`classify_defect`）
- [x] 出力 JSON バリデーター（`parse_result_json`）
- [x] pytest 14テスト整備
- [ ] OpenAI API 両対応（次フェーズに繰越）

### 🗓 フェーズ2: 評価基盤（着手予定）
- [ ] `classify_batch` 実装（10件/バッチ）
- [ ] `validate_classification` 実装（pydantic）
- [ ] 人間ラベラー間の一致率（カッパ係数）測定
- [ ] `calc_agreement_rate` 実装
- [ ] 合成データ100件でのベンチマーク

### 🗓 フェーズ3: 実用化
- [ ] 類似事例検索（ベクトル検索 + BM25 ハイブリッド）
- [ ] Streamlit UI で現場デモ
- [ ] kintone 連携（報告書取り込み → 自動分類）

---

## 動作環境

- **Python**: 3.10 以上
- **LLM API**: Claude (Anthropic) 既定モデル `claude-sonnet-4-20250514`
- **依存ライブラリ**: anthropic / pyyaml / pandas / python-dotenv / pytest

---

## ライセンス

MIT License. 詳細は [LICENSE](LICENSE) を参照してください。

---

## 著者

**竹中純也 (Junya Takenaka)**
- 製造業15年（加工技術5年 + 品質管理10年）
- GitHub: [@ugu00x-cell](https://github.com/ugu00x-cell)

本リポジトリは、現場の知見を LLM に接続することを目的とした個人取り組みです。
