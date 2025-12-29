import os
import shutil
from PIL import Image
from sentence_transformers import SentenceTransformer, util

# --- CONFIGURATION ---
CATEGORIES = [
    "meme", 
    "screenshot", 
    "landscape", 
    "people", 
    "documents", 
    "food", 
    "animals", 
    "cars"
]

class OpticSorter:
    def __init__(self):
        print("👁️  Loading Vision Model (CLIP)...")
        self.model = SentenceTransformer('clip-ViT-B-32')
        print("✓ Model Loaded. Computing category pathways...")
        self.category_embeddings = self.model.encode(CATEGORIES)

    def sort_folder(self, folder_path):
        if not os.path.exists(folder_path):
            print(f"❌ Folder not found: {folder_path}")
            return

        print(f"\n📂 Scanning: {folder_path}")
        
        # Get all images
        files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]
        
        if not files:
            print("No images found to sort.")
            return

        for file in files:
            self.process_image(folder_path, file)

    def process_image(self, folder_path, filename):
        file_path = os.path.join(folder_path, filename)
        
        try:
            image = Image.open(file_path)
            image_emb = self.model.encode(image)
            
            # Compare image against categories
            scores = util.cos_sim(image_emb, self.category_embeddings)[0]
            best_category_idx = scores.argmax()
            best_category = CATEGORIES[best_category_idx]
            confidence = scores[best_category_idx]

            # Move File if confidence is high enough
            if confidence > 0.2: 
                target_dir = os.path.join(folder_path, best_category)
                os.makedirs(target_dir, exist_ok=True)
                
                new_path = os.path.join(target_dir, filename)
                shutil.move(file_path, new_path)
                print(f"✓ Moved '{filename}' -> 📁 {best_category} (Conf: {confidence:.2f})")
            else:
                print(f"Skipped '{filename}' (Unsure what this is)")

        except Exception as e:
            print(f"⚠️ Error processing {filename}: {e}")

if __name__ == "__main__":
    # Matches your current directory structure
    target_folder = r"D:\projects\optic_sort\test_images" 
    
    if not os.path.exists(target_folder):
        os.makedirs(target_folder)
        print(f"Created test folder at {target_folder}.\n👉 Please put some images there and run this again!")
    else:
        sorter = OpticSorter()
        sorter.sort_folder(target_folder)