# config.py — パス管理と環境設定
import os
from pathlib import Path


def get_dirs():
    # このファイルが置かれているフォルダ（＝オプティム/）を基準にする
    base_dir = Path(os.environ.get("DRAW_DATA_ROOT", Path(__file__).resolve().parent))
    print(f"[Config] Base directory: {base_dir}")

    raw_data_dir = base_dir / "sample_data"   # 入力（描画ログ・画像）
    result_base_dir = base_dir / "result"     # 出力（解析結果）

    dirs = {
        "root": base_dir,
        "raw_data": raw_data_dir,
        "result_root": result_base_dir,
        "stroke_out": result_base_dir / "stroke_metrics",
        "dino_out": result_base_dir / "dinov2_features",
        "clip_out": result_base_dir / "clip_scores",
        "summary_out": result_base_dir / "summary_analysis",
    }

    for key, path in dirs.items():
        if key not in ["root", "raw_data"]:
            path.mkdir(parents=True, exist_ok=True)

    return dirs
