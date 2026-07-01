# [機能名]: DINOv2構造分析（ディレクトリ構造完全対応・詳細ログ版）
# ファイル名: 02_run_dino.py

import os
import re
import torch
import numpy as np
import pandas as pd
from PIL import Image
from torchvision import transforms
from tqdm import tqdm
import timm
import config

class DinoStructureAnalyzer:
    def __init__(self):
        self.dirs = config.get_dirs()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[Info] Device: {self.device}")
        
        print("Loading DINOv2 model (ViT-Small, 518px) via timm...")
        try:
            self.model = timm.create_model(
                'vit_small_patch14_dinov2.lvd142m',
                pretrained=True,
                num_classes=0,
                img_size=518
            )
            self.model.eval()
            self.model.to(self.device)
        except Exception as e:
            print(f"[Error] timmモデルのロード失敗: {e}")
            raise e
        
        self.transform = transforms.Compose([
            transforms.Resize((518, 518)), 
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def get_bbox_from_log(self, log_path):
        """log.txtから描画範囲を取得"""
        xs, ys = [], []
        if not log_path.exists(): return None
            
        try:
            with open(log_path, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    if "Pencil" in line or "Eraser" in line:
                        coords = re.findall(r'[xy]=([\d\.]+)', line)
                        if len(coords) >= 2:
                            xs.append(float(coords[0]))
                            ys.append(float(coords[1]))
            if not xs: return None
            margin = 20 
            return (min(xs)-margin, min(ys)-margin, max(xs)+margin, max(ys)+margin)
        except Exception:
            return None

    def preprocess_image(self, img_path, bbox=None):
        try:
            img = Image.open(img_path).convert('RGB')
            # BBox切り抜き
            if bbox:
                w, h = img.size
                left, top, right, bottom = max(0, bbox[0]), max(0, bbox[1]), min(w, bbox[2]), min(h, bbox[3])
                if right > left and bottom > top:
                    img = img.crop((left, top, right, bottom))

            # 正方形パディング
            w, h = img.size
            max_dim = max(w, h)
            new_img = Image.new("RGB", (max_dim, max_dim), (255, 255, 255))
            new_img.paste(img, ((max_dim - w) // 2, (max_dim - h) // 2))
            
            return self.transform(new_img).unsqueeze(0)
        except Exception:
            return None

    def get_features(self, img_tensor):
        if img_tensor is None: return None
        try:
            img_tensor = img_tensor.to(self.device)
            with torch.no_grad():
                features = self.model(img_tensor)
            return features.cpu().numpy()[0]
        except Exception:
            return None

    def calculate_similarity(self, feat1, feat2):
        if feat1 is None or feat2 is None: return None
        n1 = np.linalg.norm(feat1)
        n2 = np.linalg.norm(feat2)
        if n1 == 0 or n2 == 0: return 0.0
        return float(np.dot(feat1, feat2) / (n1 * n2))

    def run(self):
        input_root = self.dirs["raw_data"]
        output_dir = self.dirs["dino_out"]
        
        # rawディレクトリ直下のフォルダ（oldman, yongman等）を取得
        char_dirs = [d for d in input_root.iterdir() if d.is_dir()]
        print(f"Target Characters: {len(char_dirs)}")
        
        results = []

        for char_dir in char_dirs:
            char_name = char_dir.name
            
            # 1. お手本画像の探索（キャラフォルダの直下のみを見る）
            # 隠しファイル(._)を除外し、drawing.png または original.png を探す
            teacher_img_path = None
            potential_teachers = [
                p for p in char_dir.iterdir() 
                if p.is_file() and p.name in ["drawing.png", "original.png"] and not p.name.startswith("._")
            ]
            
            if potential_teachers:
                teacher_img_path = potential_teachers[0]
                print(f"[{char_name}] Teacher Found: {teacher_img_path.name}")
            else:
                print(f"[{char_name}] Skip: Teacher image (drawing.png) not found in root.")
                continue
                
            # お手本の特徴抽出
            img_tensor_teacher = self.preprocess_image(teacher_img_path, bbox=None)
            feat_teacher = self.get_features(img_tensor_teacher)
            if feat_teacher is None:
                print(f"[{char_name}] Error: Failed to process teacher image.")
                continue

            # 2. ユーザーデータの探索 (サブフォルダ内のlog.txtを探す)
            log_files = list(char_dir.glob("**/log.txt"))
            
            valid_count = 0
            for log_path in tqdm(log_files, desc=f"Analyzing {char_name}", leave=False):
                trial_dir = log_path.parent
                file_id = trial_dir.name
                
                # 画像を探す（log.txtと同じフォルダ内）
                images = list(trial_dir.glob("*.png")) + list(trial_dir.glob("*.jpg"))
                target_img_path = None
                
                for img in images:
                    # ゴミファイル除外
                    if img.name.startswith("._"): continue
                    
                    # プロットやヒートマップ画像を除外
                    if "plot" in img.name or "heatmap" in img.name: continue
                    
                    # ユーザーフォルダ内なら drawing.png でもOKとする
                    target_img_path = img
                    break
                
                if not target_img_path:
                    continue

                # 特徴抽出と計算
                bbox = self.get_bbox_from_log(log_path)
                img_tensor_user = self.preprocess_image(target_img_path, bbox)
                feat_user = self.get_features(img_tensor_user)
                
                similarity = self.calculate_similarity(feat_teacher, feat_user)
                
                if similarity is not None:
                    valid_count += 1
                    is_expert = 1 if ("expert" in file_id.lower() or "経験者" in file_id) else 0
                    is_ai = 1 if "ai_sketch" in file_id.lower() else 0
                    group = "Expert" if is_expert else "Beginner"

                    results.append({
                        "filename": file_id,
                        "Character": char_name,
                        "Group": group,
                        "Is_AI": is_ai,
                        "Structure_Similarity": similarity,
                        "img_path": str(target_img_path)
                    })
            
            print(f"  -> Processed {valid_count} sketches for {char_name}")

        # 保存
        if results:
            df = pd.DataFrame(results)
            save_path = output_dir / "dino_structure_similarity.csv"
            df.to_csv(save_path, index=False)
            print(f"\n[DINOv2] Analysis Completed.")
            print(f"Saved to: {save_path}")
            print(f"Total Records: {len(df)}")
        else:
            print("\n[Warning] No results generated. Please check if 'drawing.png' exists directly inside character folders.")

if __name__ == "__main__":
    analyzer = DinoStructureAnalyzer()
    analyzer.run()