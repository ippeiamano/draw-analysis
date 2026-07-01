import os
import re
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 設定：ここを変更してください
# ==========================================

# 1. 打ち切りたいストローク番号
CUTOFF_STROKE_ID = 26

# 2. 対象ディレクトリ（WSLパス）
TARGET_DIR = "/mnt/c/Users/PC_User/OneDrive/デスクトップ/大学院/研究/how-to-draw/LSLTime/データ/raw/oldman/beginner_0_right_large_じゃち_20260120_134312"

# 3. 入出力ファイル名
INPUT_LOG_NAME = "log.txt"
OUTPUT_IMAGE_NAME = f"drawing_upto_{CUTOFF_STROKE_ID}_vector.png" # ファイル名にvectorを追加
OUTPUT_LOG_NAME = f"log_upto_{CUTOFF_STROKE_ID}.txt"

# 4. 描画設定
BRUSH_RADIUS = 3.0    # 線の太さ
BRUSH_COLOR = "black" # 線の色
ERASER_RADIUS = 15.0  # 消しゴムの半径
TARGET_WIDTH = 834
TARGET_HEIGHT = 1194

# ==========================================

def save_vector_snapshot():
    input_path = os.path.join(TARGET_DIR, INPUT_LOG_NAME)
    output_img_path = os.path.join(TARGET_DIR, OUTPUT_IMAGE_NAME)
    output_log_path = os.path.join(TARGET_DIR, OUTPUT_LOG_NAME)

    if not os.path.exists(input_path):
        print(f"エラー: ファイルが見つかりません -> {input_path}")
        return

    print(f"処理開始: ストローク #{CUTOFF_STROKE_ID} までのデータをベクトル解析します...")

    with open(input_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # ストロークごとに分割
    parts = re.split(r'(--- ストローク開始 \(#\d+\) ---)', content)
    
    filtered_content = parts[0] # 保存用ログのヘッダー
    
    # ベクトル描画用のデータ構造
    # Points: [{'x': x, 'y': y, 'stroke_id': id, 'seq': sequence_number}, ...]
    current_ink = [] 
    seq_counter = 0 # 線の連続性を判定するための通し番号

    current_id = 0
    
    # メインループ
    for i in range(1, len(parts), 2):
        header = parts[i]
        body = parts[i+1]

        # ID抽出
        match = re.search(r'#(\d+)', header)
        if match:
            current_id = int(match.group(1))
        
        # 指定ID以下なら処理
        if current_id <= CUTOFF_STROKE_ID:
            filtered_content += header + body
            
            lines = body.strip().split('\n')
            for line in lines:
                line = line.strip()
                if not line: continue

                # ツール判定
                tool = None
                if "[Pencil" in line: tool = "Pencil"
                elif "[Eraser" in line: tool = "Eraser"
                
                if not tool: continue

                # 座標抽出
                mx = re.search(r"x=([\d\.]+)", line)
                my = re.search(r"y=([\d\.]+)", line)
                
                if mx and my:
                    x = float(mx.group(1))
                    y = float(my.group(1))
                    
                    if tool == "Pencil":
                        # インクを追加（通し番号 seq を付与）
                        current_ink.append({
                            'x': x, 
                            'y': y, 
                            'stroke_id': current_id,
                            'seq': seq_counter
                        })
                        seq_counter += 1
                        
                    elif tool == "Eraser":
                        # 既存のインクから、消しゴム範囲内の点を削除
                        r2 = ERASER_RADIUS ** 2
                        # リスト内包表記で高速フィルタリング
                        current_ink = [
                            p for p in current_ink 
                            if (p['x'] - x)**2 + (p['y'] - y)**2 > r2
                        ]
        else:
            break

    # 1. ログファイル保存
    with open(output_log_path, 'w', encoding='utf-8') as f:
        f.write(filtered_content)
    print(f"ログ保存完了: {output_log_path}")

    # 2. ベクトル画像生成
    if not current_ink:
        print("描画データがありません。")
        return

    print("画像生成中 (ベクトルモード)...")
    
    fig, ax = plt.subplots(figsize=(TARGET_WIDTH/72, TARGET_HEIGHT/72), dpi=72)
    ax.set_xlim(0, TARGET_WIDTH)
    ax.set_ylim(0, TARGET_HEIGHT)
    ax.invert_yaxis() # Y軸反転
    ax.axis("off")    # 枠線などを消す

    # データをストロークIDごとにグループ化
    ink_by_stroke = {}
    for p in current_ink:
        sid = p['stroke_id']
        if sid not in ink_by_stroke:
            ink_by_stroke[sid] = []
        ink_by_stroke[sid].append(p)
    
    # ストロークごとに線を描画
    # 消された部分（seqが連続していない部分）は線を切る
    for sid, points in ink_by_stroke.items():
        # 通し番号順にソート
        points.sort(key=lambda item: item['seq'])
        
        xs = []
        ys = []
        
        if not points: continue
        
        # 最初の点
        xs.append(points[0]['x'])
        ys.append(points[0]['y'])
        last_seq = points[0]['seq']
        
        for k in range(1, len(points)):
            curr_seq = points[k]['seq']
            
            # 通し番号が連続していない＝間に消しゴムが入った
            if curr_seq != last_seq + 1:
                # np.nanを入れるとmatplotlibはそこで線を切ってくれる
                xs.append(np.nan)
                ys.append(np.nan)
            
            xs.append(points[k]['x'])
            ys.append(points[k]['y'])
            last_seq = curr_seq
            
        # 線を描画
        ax.plot(xs, ys, color=BRUSH_COLOR, linewidth=BRUSH_RADIUS, solid_capstyle='round')

    plt.savefig(output_img_path, bbox_inches='tight', pad_inches=0)
    plt.close()
    
    print(f"画像保存完了: {output_img_path}")

if __name__ == "__main__":
    save_vector_snapshot()