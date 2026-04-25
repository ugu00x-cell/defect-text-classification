"""pytest共通設定：リポジトリルートと src/ を import path に追加する。

- ROOT を path に入れることで `from src.classify import ...` が解決
- src/ を path に入れることで Phase2 モジュールの相互importが解決
  （classifier_local.py の `from classifier import ...` 等）
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
for p in (ROOT, SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
