# Defect Text Classification

[![Tests](https://github.com/ugu00x-cell/defect-text-classification/actions/workflows/python-tests.yml/badge.svg)](https://github.com/ugu00x-cell/defect-text-classification/actions/workflows/python-tests.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![LLM](https://img.shields.io/badge/LLM-Claude%2FGPT-purple.svg)](https://www.anthropic.com/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Phase2--Local%20LLM-brightgreen.svg)]()
[![Local LLM](https://img.shields.io/badge/Local-Ollama%20%2B%20gemma3%3A4b-orange.svg)]()

> **製造業15年の現場経験 × LLMによる不良報告書の自動分類フレームワーク**
>
> ### 🔒 社外APIなし・ゼロコストで実現する製造業の不良分類システム

品質管理の現場で日々書かれる**不良内容（自由記述）**を、**故障モード別に自動分類する**フレームワークです。
**社外秘データを外部APIに送れない企業**でも、ローカルLLM（Ollama + gemma3:4b）で同等の分析が可能か検証します。

> ✅ **Phase 1**: 4カテゴリ「現象軸」分類（Claude API、`classify_defect()` 単発関数）
> ✅ **Phase 2**: 8カテゴリ細分化 + ローカルLLM対応 + 精度比較フレーム

### なぜローカルLLMか

製造業の品質管理データには **顧客名・型番・社内不良コード・取引先情報** が混入しがちで、
情報システム部門が外部API送信を許可しないケースが大多数です。
本リポジトリは「Claude API版」と「Ollama (gemma3:4b) 版」を **同一インターフェース** で実装し、
精度・処理時間・コストを直接比較できるようにしました。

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
| **自然言語データ系（本リポジトリ）** | `defect-text-classification` | 不良報告書のLLM分類（Claude / Ollama 両対応） | ✅ Phase 2 実装済み |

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
│   ├── classify.py                 # ✅ Phase1: classify_defect() 単発分類
│   ├── run_classification.py       # ✅ Phase1: CLI（mock / api）
│   ├── generate_data.py            # ✅ Phase2: 100件合成データ生成
│   ├── classifier.py               # ✅ Phase2: Claude API版（10件バッチ）
│   ├── classifier_local.py         # ✅ Phase2: Ollama (gemma3:4b) 版
│   └── compare.py                  # ✅ Phase2: summary / prompt-eval / benchmark
│
├── data/
│   ├── categories.yaml             # ✅ Phase1: 4カテゴリ分類体系
│   ├── categories_v2.yaml          # ✅ Phase2: 8カテゴリ細分化体系
│   ├── sample_defects.csv          # Phase1: 10件（category + location 2軸）
│   ├── sample_defects_20.csv       # Phase1: 20件（4カテゴリ）
│   ├── defects_raw.csv             # Phase2: 100件（8カテゴリ・seed=42）
│   ├── defects_classified.csv      # Phase2: Claude実行結果（gitignore）
│   └── defects_classified_local.csv# Phase2: Ollama実行結果（gitignore）
│
├── results/
│   └── mock_result.csv             # Phase1 mockのサンプル出力
│
└── tests/
    ├── test_classify.py            # Phase1: 14テスト
    ├── test_classifier.py          # Phase2: Claude版 8テスト
    ├── test_classifier_local.py    # Phase2: Ollama版 7テスト
    └── test_compare.py             # Phase2: 比較ロジック 8テスト
```

**全37テストPASS**（API/Ollama呼び出しは全て MagicMock で置換）。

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

現在 **37テストPASS**。API/Ollama 呼び出しは全て `MagicMock` で置き換えられているため、APIキーやOllama起動なしで全テストが走ります。

---

## Phase 2: 8カテゴリ細分化 + ローカルLLM対応

### フロー図

```
                        ┌──────────────────────────┐
                        │ data/defects_raw.csv     │
                        │ 100件・8カテゴリ正解付き    │
                        └────────────┬─────────────┘
                                     │
                ┌────────────────────┴────────────────────┐
                ▼                                         ▼
   ┌──────────────────────────┐               ┌─────────────────────────┐
   │ src/classifier.py        │               │ src/classifier_local.py │
   │ Claude opus-4-6          │               │ Ollama + gemma3:4b      │
   │ 10件バッチ・JSON出力        │               │ 1件ずつ・タイムアウト30秒    │
   └─────────────┬────────────┘               └────────────┬────────────┘
                 ▼                                          ▼
   defects_classified.csv                  defects_classified_local.csv
                 └────────────────┬─────────────────────────┘
                                  ▼
                       ┌──────────────────────┐
                       │ src/compare.py       │
                       │  1) accuracy 比較    │
                       │  2) ラベル別一致率     │
                       │  3) 食い違い例3件      │
                       │  4) 揺れ表現耐性      │
                       │  5) プロンプト効果     │
                       │  6) 処理時間ベンチ     │
                       └──────────────────────┘
```

### Phase 2 セットアップ

```bash
# 共通の依存
pip install -r requirements.txt

# Ollama インストール（公式手順）
#   Windows : https://ollama.com/download/windows
#   Mac     : brew install ollama
#   Linux   : curl -fsSL https://ollama.com/install.sh | sh

# モデルを取得
ollama pull gemma3:4b

# Ollamaサーバ起動（別ターミナル）
ollama serve
```

### Phase 2 実行手順

```bash
# 0. 合成データを生成（再現性: seed=42）
python -m src.generate_data

# 1. Claude API で分類（要 ANTHROPIC_API_KEY）
python -m src.classifier

# 2. Ollama (gemma3:4b) で分類（要 ollama serve）
python -m src.classifier_local

# 3. 比較サマリ（accuracy・ラベル別・食い違い・揺れ表現）
python -m src.compare summary

# 4. プロンプトチューニング効果（分類体系あり/なしで Claude API実行）
python -m src.compare prompt-eval

# 5. 処理時間ベンチマーク（10/50/100件で API・Local 両方実行）
python -m src.compare benchmark
```

### 8カテゴリ分類体系

| key | カテゴリ | 例 |
|---|---|---|
| `bearing_noise` | ベアリング起因の異音 | 異音、ガタガタ音、キーキー鳴る |
| `thermal_displacement` | 熱変位による寸法ずれ | 朝一OK昼から外れる、連続運転で寸法ドリフト |
| `assembly_scratch` | 組立時の打痕・傷 | 打痕あり、組立時に擦り傷 |
| `alignment_error` | 芯出し・取付不良 | 芯が出ない、ボルトが締まらない |
| `dimension_oversize` | 加工寸法オーバー | オーバーサイズ、上限公差外れ |
| `dimension_undersize` | 加工寸法アンダー | アンダー、下限公差外れ |
| `surface_rust` | 錆・表面処理不良 | 錆が出ている、塗装剥げ |
| `motion_alarm` | 動作異常・アラーム | 原点復帰しない、サーボエラー |

詳細は [`data/categories_v2.yaml`](data/categories_v2.yaml) 参照。

### 想定ユーザー

- 製造業の情報システム担当（外部API禁止の壁にぶつかっている方）
- 社内AI推進担当
- 品質管理部門でDXを検討中の方

### Phase 2 検証結果サマリー（プレースホルダ）

実行結果はリポジトリ作者が後日追記します。
本リポジトリを試した方は、ぜひ Issue や Discussions で結果を共有いただけると嬉しいです。

| メトリクス | Claude opus-4-6 | Ollama gemma3:4b |
|---|---|---|
| 全体accuracy | （実行後追記） | （実行後追記） |
| 揺れ表現耐性 | （実行後追記） | （実行後追記） |
| 100件処理時間 | （実行後追記） | （実行後追記） |
| API送信先 | Anthropic（外部） | localhost のみ ✅ |
| 1件あたり想定コスト | 数円 | 0円 |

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

### ✅ Phase 1: プロンプトエンジニアリング（完了）
- [x] 分類体系 (`categories.yaml`) の作成
- [x] プロンプトテンプレートの設計（few-shot あり/なし 切替可能）
- [x] Claude API 呼び出し実装（`classify_defect`）
- [x] 出力 JSON バリデーター（`parse_result_json`）
- [x] pytest 14テスト整備

### ✅ Phase 2: 細分化分類 + ローカルLLM対応（完了）
- [x] 8カテゴリ細分化体系 (`categories_v2.yaml`) の作成
- [x] 100件合成データ生成（seed固定で再現性担保）
- [x] Claude opus-4-6 でのバッチ分類（10件/バッチ）
- [x] **Ollama (gemma3:4b) ローカルLLM版**（社外秘データ対応）
- [x] 比較検証フレーム（accuracy / ラベル別 / 食い違い / 揺れ耐性）
- [x] プロンプトチューニング効果計測モード
- [x] 処理時間ベンチマーク（10/50/100件）
- [x] pytest 23テスト追加（合計37テスト）

### 🗓 Phase 3: 評価基盤の高度化
- [ ] OpenAI API 両対応
- [ ] `validate_classification` 実装（pydantic）
- [ ] 人間ラベラー間の一致率（カッパ係数）測定
- [ ] LLM-人間の kappa 係数評価

### 🗓 Phase 4: 実用化
- [ ] 類似事例検索（ベクトル検索 + BM25 ハイブリッド）
- [ ] Streamlit UI で現場デモ
- [ ] kintone 連携（報告書取り込み → 自動分類）
- [ ] [`manufacturing-ai-toolkit`](https://github.com/ugu00x-cell/manufacturing-ai-toolkit) との連携（数値データ系との横断分析）

---

## 動作環境

- **Python**: 3.10 以上
- **LLM (クラウド)**: Claude (Anthropic) — Phase1 既定 `claude-sonnet-4-20250514` / Phase2 既定 `claude-opus-4-6`
- **LLM (ローカル)**: Ollama + `gemma3:4b`（4B parameters、CPU/GPU両対応）
- **依存ライブラリ**: anthropic / pyyaml / pandas / requests / tqdm / scikit-learn / python-dotenv / pytest

---

## ライセンス

MIT License. 詳細は [LICENSE](LICENSE) を参照してください。

---

## 著者

**竹中純也 (Junya Takenaka)**
- 製造業15年（加工技術5年 + 品質管理10年）
- GitHub: [@ugu00x-cell](https://github.com/ugu00x-cell)

本リポジトリは、現場の知見を LLM に接続することを目的とした個人取り組みです。
