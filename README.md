# How Experts Draw — 描画運動の解析パイプライン

熟練者と初心者の描画プロセス（運筆データ）を比較し、「うまさ」という暗黙知を
定量的に取り出すための解析パイプラインです。ペンの筆圧・速度・座標の時系列ログと、
描かれた絵そのものを、運動学的指標と画像モデル（DINOv2 / CLIP）の両面から分析します。

本コードは、芸術科学会論文誌に採録された論文
「How Experts Draw: Comparative Analysis of Drawing Motor Characteristics between
Experts and Novices」（第一著者） の解析基盤です。
情報処理学会 第217回HCI研究会にて学生奨励賞を受賞しました。

---

## 担当箇所


本リポジトリのコードはすべて申請者本人が単独で設計・実装しました。具体的には、

- iPad上での描画ログ収集アプリ（UI）の実装（Swift。本リポジトリには含めていません）
- 生ログ（`log.txt`）のパースと運動学的特徴量の抽出（`01_run_stroke.py`）
- DINOv2 / CLIP を用いた画像類似度の算出（`02` / `03`）
- 全指標の統合・相関分析・群間差の統計処理・論文用素材の生成（`04` / `05`）

共同研究者・指導教員は研究上の助言者であり、本コードの実装は本人が担当しています。

---

## パイプライン全体像

```
描画ログ (log.txt) ─┬─▶ 01_run_stroke  ─▶ stroke_results.csv  （筆圧・速度・画数・時間）
                    │
描いた画像 ──────────┼─▶ 02_run_dino    ─▶ dino_similarity.csv （お手本との構造類似度）
                    │
                    └─▶ 03_run_clip    ─▶ clip_results.csv    （お手本との画風類似度）
                                              │
                        04_aggregate ◀────────┘  ← 3つのCSVを結合・統合分析
                             │
                        05_paper_assets  ─▶ 統計表・箱ひげ図（論文掲載素材）
```

各スクリプトを番号順に実行することで、生ログから論文用の図表までを一気通貫で生成します。

---

## 各スクリプトの役割

| ファイル | 内容 | 主な技術 |
|---|---|---|
| `01_run_stroke.py` | 生ログをパースし、ストローク単位で描画時間・画数・平均筆圧・平均速度・総移動距離を算出。本研究の中核指標。| 正規表現パース, NumPy, pandas |
| `02_run_dino.py` | 描画画像とお手本をDINOv2 (ViT-Small)で特徴抽出し、構造的な類似度をコサイン類似度で算出。bbox切り出し・正方形パディングの前処理つき。 | PyTorch, timm, DINOv2 |
| `03_run_clip.py` |CLIP (ViT-B/32)の画像埋め込みで、お手本との画風類似度を算出。 | PyTorch, transformers, CLIP |
| `04_aggregate.py` | 3つの指標CSVを結合し、相関行列・散布図・群間差（t検定）を自動生成。統合データセットを出力。 | pandas, seaborn, SciPy |
| `05_paper_assets.py` | 論文用の記述統計表（平均±SD・Welchのt検定・効果量 Cohen's d）と高解像度の箱ひげ図を生成。 | SciPy, seaborn |
| `config.py` | 入出力パスを一元管理。環境変数 `DRAW_DATA_ROOT` で上書き可能。 | pathlib |
| `save_snapshot.py` | 生ログから任意ストローク時点の描画状態をベクター再構成。消しゴム範囲の点を幾何的に除去して途中経過を復元する自作処理。 | 正規表現, NumPy, matplotlib |

---

## 使用技術

Python / PyTorch / timm (DINOv2) / transformers (CLIP) / pandas / NumPy / SciPy / seaborn / matplotlib

---

## ディレクトリ構成

```
.
├── README.md
├── requirements.txt
├── config.py
├── 01_run_stroke.py
├── 02_run_dino.py
├── 03_run_clip.py
├── 04_aggregate.py
├── 05_paper_assets.py
├── save_snapshot.py            
└── sample_data/                 # 動作確認用データ（下記参照）
    ├── midlewoman/
    │   ├── original.png          # お手本画像
    │   ├── beginner_..._sample1/
    │   │   ├── log.txt
    │   │   └── (描いた絵).png
    │   └── expert_..._sample2/
    ├── oldman/
    └── youngman/
```

各キャラクターフォルダは、お手本画像 `original.png` と、その模写を行った試行フォルダ
（`log.txt` と描画画像を含む）で構成されます。試行フォルダ名の接頭辞
（`beginner` / `expert`）で群を判定します。

---

## 動作確認

以下の手順で、サンプルデータ（`sample_data/`）を入力としてパイプライン全体
（特徴抽出 → 画像類似度 → 統合分析 → 図表生成）が正常に動作することを確認済みです。

```bash
# 1. 依存ライブラリのインストール
pip install -r requirements.txt

# 2. パイプラインを順に実行
python 01_run_stroke.py   # 運筆ログから運動特徴量を抽出
python 02_run_dino.py     # DINOv2で構造類似度を算出
python 03_run_clip.py     # CLIPで画風類似度を算出
python 04_aggregate.py    # 指標を統合し相関・群間差を分析
python 05_paper_assets.py # 統計表・箱ひげ図を生成
```

実行すると `result/` 以下に解析結果（CSV・グラフ）が生成されます。
`result/` はサイズの都合でリポジトリには含めていません。

- `02` / `03` は初回実行時に DINOv2・CLIP のモデルを自動ダウンロードします（要ネット接続）。
- GPUが無い環境でも動作します（自動的にCPUで実行されます）。

> **サンプルデータについて**
> `sample_data/` は動作確認用に申請者本人と協力者が描いたものであり、実際の実験結果ではありません
> （`expert` とラベル付けした絵は経験者が描いたものです）。
> 熟練者／初心者の統計的比較は、本番の被験者データ（23名）で行っています。
> 被験者を対象とした実データは、研究倫理上の配慮から公開していません。

---

## 研究成果

- **[論文]** How Experts Draw: Comparative Analysis of Drawing Motor Characteristics
  between Experts and Novices, 芸術科学会論文誌, 2026（第一著者・査読あり・採録）
- **[受賞]** 情報処理学会 第217回HCI研究会 学生奨励賞, 2026
- **[招待講演]** NICOGRAPH International 2026
