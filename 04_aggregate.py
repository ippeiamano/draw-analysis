# [機能名]: 全指標統合分析・相関図作成・「面白い結果」の自動抽出
# ファイル名: 04_aggregate.py

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import config
import os
from scipy import stats

# グラフのスタイル設定
sns.set_theme(style="whitegrid")
plt.rcParams['figure.dpi'] = 150 # 画質を少し良くする

def save_plot(fig, output_dir, filename):
    """グラフ保存のヘルパー関数"""
    path = output_dir / filename
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    return path

def analyze_correlations(df, target_cols, title_prefix, save_dir, highlight_dir):
    """
    全指標の相関図を作成し、相関が強い「面白い」組み合わせを自動抽出する
    """
    # 1. 全指標の相関行列ヒートマップ
    corr_matrix = df[target_cols].corr()
    
    # マスク作成（右上半分を隠す）
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm', fmt=".2f", vmin=-1, vmax=1,
                cbar_kws={"shrink": .8}, ax=ax)
    ax.set_title(f"{title_prefix}: Feature Correlation Matrix (All Metrics)")
    save_plot(fig, save_dir, f"{title_prefix}_correlation_heatmap.png")

    # 2. 【面白い結果抽出】相関が強いペアTop3を探す
    # 重複と自己相関を除外してリスト化
    corr_pairs = corr_matrix.unstack().sort_values(key=abs, ascending=False)
    seen = set()
    top_pairs = []
    
    for (var1, var2), val in corr_pairs.items():
        if var1 == var2: continue
        if (var2, var1) in seen: continue
        seen.add((var1, var2))
        top_pairs.append((var1, var2, val))
        if len(top_pairs) >= 3: break # Top3まで

    # 抽出したペアの散布図を作成して特別フォルダに保存
    for i, (var1, var2, val) in enumerate(top_pairs):
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.scatterplot(
            data=df, x=var1, y=var2, hue="Group", style="Group",
            palette={"Expert": "#e74c3c", "Beginner": "#3498db"}, s=100, alpha=0.8, ax=ax
        )
        ax.set_title(f"High Correlation #{i+1} (r={val:.2f})\n{var1} vs {var2}")
        
        # 保存名にランクと変数名を入れる
        fname = f"TopCorr_{i+1}_{var1}_vs_{var2}.png"
        if title_prefix != "All": fname = f"{title_prefix}_{fname}"
        
        save_plot(fig, highlight_dir, fname)
        print(f"  ★ 発見(相関): {var1} と {var2} の関係 (r={val:.2f}) -> {fname}")

def analyze_group_differences(df, target_cols, title_prefix, save_dir, highlight_dir):
    """
    初心者vs熟練者の差が最も大きい「面白い」指標を自動抽出する
    """
    # t検定で有意差（t値の絶対値）が大きい順にランク付け
    results = []
    groups = df["Group"].unique()
    if len(groups) != 2: return # Expert/Beginnerの2群のみ対応

    g1 = df[df["Group"] == "Expert"]
    g2 = df[df["Group"] == "Beginner"]

    for col in target_cols:
        if df[col].nunique() <= 1: continue # 値が一定ならスキップ
        t_stat, p_val = stats.ttest_ind(g1[col], g2[col], equal_var=False)
        results.append((col, abs(t_stat), p_val))

    # t値が大きい順（差が明確な順）にソート
    results.sort(key=lambda x: x[1], reverse=True)
    top_diffs = results[:3] # Top3

    # 抽出した指標の箱ひげ図を作成して特別フォルダに保存
    for i, (col, t_val, p_val) in enumerate(top_diffs):
        fig, ax = plt.subplots(figsize=(7, 6))
        sns.boxplot(
            data=df, x="Group", y=col, order=["Beginner", "Expert"],
            palette={"Expert": "#e74c3c", "Beginner": "#3498db"}, ax=ax
        )
        sns.stripplot(
            data=df, x="Group", y=col, order=["Beginner", "Expert"],
            color="black", alpha=0.3, jitter=True, ax=ax
        )
        
        sig_text = "**" if p_val < 0.01 else "*" if p_val < 0.05 else ""
        ax.set_title(f"Big Difference #{i+1} (t={t_val:.1f}{sig_text})\nMetric: {col}")
        
        fname = f"TopDiff_{i+1}_{col}.png"
        if title_prefix != "All": fname = f"{title_prefix}_{fname}"
        
        save_plot(fig, highlight_dir, fname)
        print(f"  ★ 発見(群間差): {col} で大きな差 (p={p_val:.4f}) -> {fname}")

def main():
    dirs = config.get_dirs()
    output_dir = dirs["summary_out"]
    
    # 「面白い結果」を保存する特別ディレクトリ
    highlight_dir = output_dir / "interesting_findings"
    highlight_dir.mkdir(exist_ok=True)
    
    print("--- 最終統合分析を開始します ---")
    print(f"面白い結果の保存先: {highlight_dir}")

    # 1. CSV読み込み
    try:
        df_stroke = pd.read_csv(dirs["stroke_out"] / "stroke_results.csv")
        df_dino = pd.read_csv(dirs["dino_out"] / "dino_structure_similarity.csv")
        df_clip = pd.read_csv(dirs["clip_out"] / "clip_results.csv")
    except FileNotFoundError as e:
        print(f"[Error] CSVが見つかりません: {e}")
        return

    # 2. 結合
    df_merged = pd.merge(df_stroke, df_dino, on=["filename", "Character"], how="inner", suffixes=("", "_dino"))
    df_merged = pd.merge(df_merged, df_clip, on=["filename", "Character"], how="inner", suffixes=("", "_clip"))
    if "Group_dino" in df_merged.columns: df_merged.drop(columns=["Group_dino"], inplace=True)
    if "Group_clip" in df_merged.columns: df_merged.drop(columns=["Group_clip"], inplace=True)
    
    # 統合データの保存
    df_merged.to_csv(output_dir / "final_integrated_dataset.csv", index=False, encoding='utf-8_sig')
    print(f"データ統合完了: {len(df_merged)} 件")

    # 分析対象カラム（ストローク指標 + DINO + CLIP）
    target_cols = [
        "Stroke_Count",           # ストローク数（画数）
        "Total_Duration",         # 描画時間
        "Avg_Speed",              # 平均速度
        "Avg_Force",              # 平均筆圧
        "Structure_Similarity",   # DINOスコア（構造）
        "CLIP_Image_Similarity"   # CLIPスコア（画風）
    ]

    # --- A. 全体分析 & インサイト抽出 ---
    print("\n[Analysis] All Data")
    analyze_correlations(df_merged, target_cols, "All", output_dir, highlight_dir)
    analyze_group_differences(df_merged, target_cols, "All", output_dir, highlight_dir)

    # --- B. キャラクター別分析 ---
    char_output_dir = output_dir / "by_character"
    char_output_dir.mkdir(exist_ok=True)
    
    characters = df_merged["Character"].unique()
    print(f"\n[Analysis] Character-wise ({len(characters)} characters)")
    
    for char in characters:
        df_char = df_merged[df_merged["Character"] == char]
        if len(df_char) < 5: continue
        
        # キャラごとのデータ保存
        df_char.to_csv(char_output_dir / f"{char}_data.csv", index=False, encoding='utf-8_sig')
        
        # 相関図作成（インサイト抽出はファイルが増えすぎるので全体のみにするが、必要なら追加可）
        # ここでは基本的な相関行列のみ作成
        corr_matrix = df_char[target_cols].corr()
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm', fmt=".2f", vmin=-1, vmax=1, ax=ax)
        ax.set_title(f"{char}: Correlation Matrix")
        save_plot(fig, char_output_dir, f"{char}_correlation_heatmap.png")

    print("\n" + "="*50)
    print("分析完了！ 以下のフォルダを確認してください:")
    print(f"1. 全体の相関図など: {output_dir}")
    print(f"2. ★特に面白い結果★: {highlight_dir}")
    print(f"   (相関が強いペアの散布図や、差が大きい指標の箱ひげ図がここに集まっています)")
    print(f"3. キャラ別データ: {char_output_dir}")
    print("="*50)

if __name__ == "__main__":
    main()