# [機能名]: 論文掲載用の統計表・箱ひげ図・検定結果を一括生成する
# ファイル名: 05_paper_assets.py

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
import config
import os

# 論文用の高画質設定
sns.set_theme(style="whitegrid", context="paper", font_scale=1.4)
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.bbox'] = 'tight'

def perform_ttest(df, col, group_col="Group"):
    """Welchのt検定を行い、統計量と判定結果を返す"""
    groups = df[group_col].unique()
    if len(groups) != 2: return None
    
    # "Expert" と "Beginner" を特定
    g1 = df[df[group_col] == "Expert"][col]
    g2 = df[df[group_col] == "Beginner"][col]
    
    t_stat, p_val = stats.ttest_ind(g1, g2, equal_var=False)
    
    # 効果量 (Cohen's d) の計算
    n1, n2 = len(g1), len(g2)
    s1, s2 = np.var(g1, ddof=1), np.var(g2, ddof=1)
    s_pooled = np.sqrt(((n1 - 1) * s1 + (n2 - 1) * s2) / (n1 + n2 - 2))
    cohens_d = (np.mean(g1) - np.mean(g2)) / s_pooled
    
    return {
        "t_stat": t_stat,
        "p_value": p_val,
        "cohens_d": cohens_d,
        "significance": "**" if p_val < 0.01 else "*" if p_val < 0.05 else "n.s."
    }

def create_descriptive_table(df, targets, save_dir):
    """
    論文用の記述統計表（平均±標準偏差, t検定結果）を作成
    """
    records = []
    
    for col in targets:
        # グループごとの統計量
        desc = df.groupby("Group")[col].agg(['mean', 'std', 'count'])
        
        # t検定
        ttest = perform_ttest(df, col)
        
        row = {
            "Metric": col,
            "Beginner Mean": f"{desc.loc['Beginner', 'mean']:.2f}",
            "Beginner SD": f"{desc.loc['Beginner', 'std']:.2f}",
            "Expert Mean": f"{desc.loc['Expert', 'mean']:.2f}",
            "Expert SD": f"{desc.loc['Expert', 'std']:.2f}",
        }
        
        if ttest:
            row["t-value"] = f"{ttest['t_stat']:.2f}"
            row["p-value"] = f"{ttest['p_value']:.4f}"
            row["Sig."] = ttest['significance']
            row["Cohen's d"] = f"{ttest['cohens_d']:.2f}"
            
        records.append(row)
    
    # CSV保存
    out_df = pd.DataFrame(records)
    out_df.to_csv(save_dir / "table1_descriptive_stats.csv", index=False, encoding='utf-8_sig')
    print(f"  -> 表を作成しました: table1_descriptive_stats.csv")

def plot_distributions(df, targets, save_dir):
    """
    各指標ごとの箱ひげ図（Box Plot）を作成
    """
    for col in targets:
        plt.figure(figsize=(6, 5))
        
        # 箱ひげ図を描画
        # showfliers=False にして外れ値を消し、stripplotで実際の点を重ねて表示します
        sns.boxplot(
            x="Group", y=col, data=df, 
            palette={"Expert": "#ffcccc", "Beginner": "#cce5ff"}, 
            order=["Beginner", "Expert"],
            width=0.5,
            showfliers=False 
        )
        
        # 個々のデータ点（ストリッププロット）を重ねる（データの分布実態を見せるため）
        sns.stripplot(
            x="Group", y=col, data=df, 
            color="black", alpha=0.4, jitter=True, 
            order=["Beginner", "Expert"],
            size=4
        )
        
        # t検定の結果をタイトルに表示
        ttest = perform_ttest(df, col)
        if ttest:
            title_text = f"{col}\n(p = {ttest['p_value']:.4f})"
        else:
            title_text = col
            
        plt.title(title_text)
        plt.xlabel("")
        plt.ylabel("Score / Value")
        
        # ファイル名調整
        safe_col = col.replace("/", "_").replace(" ", "_")
        plt.savefig(save_dir / f"fig_{safe_col}_boxplot.png")
        plt.close()
        print(f"  -> 箱ひげ図を作成しました: fig_{safe_col}_boxplot.png")

def main():
    dirs = config.get_dirs()
    output_dir = dirs["result_root"] / "paper_assets"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("--- 論文用素材の生成を開始します（箱ひげ図版） ---")
    print(f"保存先: {output_dir}")

    # 1. 統合データの読み込み
    try:
        master_path = dirs["summary_out"] / "final_integrated_dataset.csv"
        if not master_path.exists():
            print("[Error] final_integrated_dataset.csv が見つかりません。先に 04_aggregate.py を実行してください。")
            return
        df = pd.read_csv(master_path)
    except Exception as e:
        print(f"[Error] データの読み込み失敗: {e}")
        return

    # 分析対象とする指標
    target_metrics = [
        "Stroke_Count",           # ストローク
        "Total_Duration",         # 時間
        "Avg_Speed",              # 速度
        "Avg_Force",              # 筆圧
        "Structure_Similarity",   # DINOスコア
        "CLIP_Image_Similarity"   # CLIPスコア
    ]
    
    if "Human_Score" in df.columns:
        target_metrics.append("Human_Score")

    # 2. 表の作成
    print("\n[Step 1] 記述統計表の作成...")
    create_descriptive_table(df, target_metrics, output_dir)

    # 3. 図の作成 (箱ひげ図)
    print("\n[Step 2] 箱ひげ図の作成...")
    plot_distributions(df, target_metrics, output_dir)
    
    print("\n" + "="*50)
    print("完了しました。")
    print(f"フォルダ '{output_dir}' 内の *_boxplot.png を確認してください。")
    print("="*50)

if __name__ == "__main__":
    main()