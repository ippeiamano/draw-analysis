# [機能名]: 生ログデータからストローク特徴量を抽出し保存する
# ファイル名: 01_run_stroke.py

import os
import re
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import config  # 作成したconfig.pyをインポート

def parse_log_file(file_path):
    """
    1つのlog.txtを読み込み、ストロークごとのデータリストを返す
    """
    strokes = []
    current_stroke = []
    
    try:
        # エンコーディングエラー対策
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            lines = f.readlines()

        for line in lines:
            # 座標データが含まれる行を処理 (Pencil または Eraser)
            if "Pencil" in line or "Eraser" in line:
                # 正規表現で値を抽出
                x_match = re.search(r'x=([\d\.]+)', line)
                y_match = re.search(r'y=([\d\.]+)', line)
                f_match = re.search(r'force=([\d\.]+)', line)
                t_match = re.search(r'LSL_T=([\d\.:]+)', line) # LSLタイムスタンプ優先

                if x_match and y_match:
                    data = {
                        'x': float(x_match.group(1)),
                        'y': float(y_match.group(1)),
                        'force': float(f_match.group(1)) if f_match else 0.0,
                        'timestamp': float(t_match.group(1)) if t_match else 0.0
                    }
                    
                    # 筆圧感知がある場合のみストロークとして記録
                    if data['force'] > 0:
                        current_stroke.append(data)
                    else:
                        # 筆圧0になったらストローク終了とみなす
                        if current_stroke:
                            strokes.append(pd.DataFrame(current_stroke))
                            current_stroke = []
        
        # 最後のストロークを追加
        if current_stroke:
            strokes.append(pd.DataFrame(current_stroke))

    except Exception as e:
        print(f"[Warning] Error parsing {file_path.name}: {e}")
        return []

    return strokes

def calculate_features(strokes, file_path):
    """
    ストロークデータから特徴量を計算
    """
    if not strokes:
        return None

    # 全ポイント結合
    all_points = pd.concat(strokes)
    
    # --- 計算ロジック ---
    # 1. 時間
    total_duration = all_points['timestamp'].max() - all_points['timestamp'].min()
    
    # 2. ストローク数
    stroke_count = len(strokes)
    
    # 3. 平均筆圧
    avg_force = all_points['force'].mean()
    
    # 4. 距離と速度
    total_distance = 0
    velocities = []
    
    for s in strokes:
        if len(s) < 2: continue
        diffs = s[['x', 'y']].diff().dropna()
        dists = np.sqrt(diffs['x']**2 + diffs['y']**2)
        dist_sum = dists.sum()
        total_distance += dist_sum
        
        time_diff = s['timestamp'].max() - s['timestamp'].min()
        if time_diff > 0:
            velocities.append(dist_sum / time_diff)

    avg_speed = np.mean(velocities) if velocities else 0

    # --- メタデータ抽出 (パスから) ---
    # 想定: .../raw/CharacterName/User_ID/log.txt
    try:
        path_obj = Path(file_path)
        user_id = path_obj.parent.name      # User_ID
        character = path_obj.parent.parent.name # CharacterName
        
        # 熟練度判定 (ファイル名/フォルダ名に含まれる文字列で判定)
        is_expert = 1 if ("expert" in user_id.lower() or "経験者" in user_id) else 0
        group_label = "Expert" if is_expert else "Beginner" # Novice -> Beginner統一
        
        # AIデータかどうかのフラグ (後の除外用)
        is_ai = 1 if "ai_sketch" in user_id.lower() else 0

    except Exception:
        user_id = "Unknown"
        character = "Unknown"
        is_expert = 0
        group_label = "Unknown"
        is_ai = 0

    return {
        "filename": user_id,          # 統合時のキーとして使用
        "Character": character,
        "Group": group_label,         # Expert / Beginner
        "Is_Expert": is_expert,       # 1 / 0
        "Is_AI": is_ai,               # 1 / 0
        "Total_Duration": total_duration,
        "Stroke_Count": stroke_count,
        "Total_Distance": total_distance,
        "Avg_Speed": avg_speed,
        "Avg_Force": avg_force,
        "original_path": str(file_path)
    }

def main():
    # 1. 設定読み込み
    dirs = config.get_dirs()
    input_dir = dirs["raw_data"]
    output_dir = dirs["stroke_out"]

    print(f"--- Stroke Analysis Started ---")
    print(f"Input: {input_dir}")
    print(f"Output: {output_dir}")

    # 2. ファイルリスト取得 (log.txtを再帰的に探す)
    log_files = list(input_dir.glob("**/log.txt"))
    print(f"Found {len(log_files)} log files.")

    results = []

    # 3. 順次処理
    for f in tqdm(log_files, desc="Processing Strokes"):
        # AIのlog.txtなどは形式が違う場合があるので、必要ならここでスキップ判定
        # 今回はcalculate_features内でフラグを立てる方針にします
        
        strokes = parse_log_file(f)
        
        # 特徴量計算
        # ストロークが空でも、AIデータのように「描画なし」として記録を残したい場合は
        # 空の辞書を返す等の処理が必要ですが、今回は計算できたものだけ追加します
        features = calculate_features(strokes, f)
        
        if features:
            results.append(features)

    # 4. 保存
    if results:
        df = pd.DataFrame(results)
        
        # AIデータの場合、Stroke_Countなどを0にする補正（必要なら）
        df.loc[df['Is_AI'] == 1, ['Stroke_Count', 'Total_Duration', 'Total_Distance']] = 0
        
        output_csv = output_dir / "stroke_results.csv"
        df.to_csv(output_csv, index=False)
        print(f"\nAnalysis Completed. Saved to:\n{output_csv}")
        print(f"Total Records: {len(df)}")
    else:
        print("\nNo results generated. Check input directory.")

if __name__ == "__main__":
    main()