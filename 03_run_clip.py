# [機能名]: CLIPを用いた画像スタイル類似度算出 (Refactored from 012_batch_clip_analysis.py)
# ファイル名: 03_run_clip.py

import os
import torch
import pandas as pd
import numpy as np
from PIL import Image
from tqdm import tqdm
from transformers import CLIPProcessor, CLIPModel
import config

class ClipSimilarityAnalyzer:
    def __init__(self):
        self.dirs = config.get_dirs()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[Info] Device: {self.device}")
        
        # モデルロード (ユーザーのコードに合わせて openai/clip-vit-base-patch32 を使用)
        print("Loading CLIP model (vit-base-patch32)...")
        try:
            self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
            self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
            self.model.to(self.device)
            self.model.eval()
        except Exception as e:
            print(f"[Error] CLIPモデルのロード失敗: {e}")
            raise e

    def get_image_embedding(self, image):
        """
        画像をCLIP埋め込みベクトルに変換 (ユーザーのコードのロジックを踏襲)
        """
        try:
            inputs = self.processor(images=image, return_tensors="pt").to(self.device)
            with torch.no_grad():
                # Vision Modelを通して特徴抽出
                vision_outputs = self.model.vision_model(pixel_values=inputs['pixel_values'])
                pooled_output = vision_outputs.pooler_output
                image_embeds = self.model.visual_projection(pooled_output)
                
                # 正規化
                norm = torch.norm(image_embeds, p=2, dim=-1, keepdim=True)
                embed = image_embeds / norm
            
            return embed.cpu().numpy() # (1, 512)
        except Exception as e:
            return None

    def run(self):
        input_root = self.dirs["raw_data"]
        output_dir = self.dirs["clip_out"]
        
        char_dirs = [d for d in input_root.iterdir() if d.is_dir()]
        print(f"Target Characters: {len(char_dirs)}")
        
        results = []

        for char_dir in char_dirs:
            char_name = char_dir.name
            
            # 1. お手本画像の探索 (隠しファイル除外)
            teacher_img_path = None
            potential_teachers = [
                p for p in char_dir.iterdir() 
                if p.is_file() and p.name in ["drawing.png", "original.png"] and not p.name.startswith("._")
            ]
            
            if potential_teachers:
                teacher_img_path = potential_teachers[0]
            else:
                continue # お手本がなければスキップ
                
            # お手本の特徴計算
            try:
                img_teacher = Image.open(teacher_img_path).convert("RGB")
                embed_teacher = self.get_image_embedding(img_teacher)
            except Exception:
                continue

            if embed_teacher is None: continue

            # 2. ユーザー画像の探索
            log_files = list(char_dir.glob("**/log.txt"))
            
            for log_path in tqdm(log_files, desc=f"Analyzing {char_name}", leave=False):
                trial_dir = log_path.parent
                file_id = trial_dir.name
                
                images = list(trial_dir.glob("*.png")) + list(trial_dir.glob("*.jpg"))
                target_img_path = None
                
                for img in images:
                    # ゴミファイル除外
                    if img.name.startswith("._"): continue
                    # グラフ画像等を除外
                    if "plot" in img.name or "heatmap" in img.name: continue
                    
                    target_img_path = img
                    break
                
                if not target_img_path: continue

                # 特徴計算と類似度
                try:
                    img_user = Image.open(target_img_path).convert("RGB")
                    embed_user = self.get_image_embedding(img_user)
                    
                    if embed_user is not None:
                        # コサイン類似度
                        score = (embed_teacher @ embed_user.T).item()
                        
                        results.append({
                            "filename": file_id,
                            "Character": char_name,
                            "CLIP_Image_Similarity": score
                        })
                except Exception:
                    continue

        # 保存
        if results:
            df = pd.DataFrame(results)
            save_path = output_dir / "clip_results.csv"
            df.to_csv(save_path, index=False)
            print(f"\n[CLIP] Analysis Completed.")
            print(f"Saved to: {save_path}")
            print(f"Total Records: {len(df)}")
        else:
            print("No results generated.")

if __name__ == "__main__":
    analyzer = ClipSimilarityAnalyzer()
    analyzer.run()