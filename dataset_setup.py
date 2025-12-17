import os
import shutil
import random
import glob
from pathlib import Path
from PIL import Image
from tqdm import tqdm

# Configuration
RAW_DATA_PATH = "data/raw/dataset"  # User must place unzipped data here
PROCESSED_PATH = "data/processed"
CLASSES = ["Normal", "Cataract", "Glaucoma", "Retinoblastoma"]
SPLIT_RATIO = (0.8, 0.1, 0.1)  # Train, Val, Test
SEED = 42

def setup_directories():
    if os.path.exists(PROCESSED_PATH):
        shutil.rmtree(PROCESSED_PATH)
    
    for split in ['train', 'val', 'test']:
        for cls in CLASSES:
            os.makedirs(os.path.join(PROCESSED_PATH, split, cls), exist_ok=True)

def is_valid_image(filepath):
    """Check if image file is not corrupt."""
    try:
        with Image.open(filepath) as img:
            img.verify()  # Verify that it is, in fact, an image
        return True
    except (IOError, SyntaxError):
        return False

def split_data():
    random.seed(SEED)
    setup_directories()
    
    print("🔍 Scanning and splitting dataset...")
    
    summary = {cls: {'train': 0, 'val': 0, 'test': 0} for cls in CLASSES}
    
    for cls in CLASSES:
        cls_path = os.path.join(RAW_DATA_PATH, cls)
        if not os.path.exists(cls_path):
            print(f"⚠️ Warning: Source folder for {cls} not found in {RAW_DATA_PATH}")
            continue
            
        # Get all valid images
        all_files = glob.glob(os.path.join(cls_path, "*"))
        valid_files = []
        for f in tqdm(all_files, desc=f"Verifying {cls}"):
            if is_valid_image(f):
                valid_files.append(f)
            else:
                print(f"❌ Corrupt file removed: {f}")
        
        random.shuffle(valid_files)
        
        # Calculate split indices
        total = len(valid_files)
        train_end = int(total * SPLIT_RATIO[0])
        val_end = train_end + int(total * SPLIT_RATIO[1])
        
        splits = {
            'train': valid_files[:train_end],
            'val': valid_files[train_end:val_end],
            'test': valid_files[val_end:]
        }
        
        # Move files
        for split_name, files in splits.items():
            for f in files:
                dest = os.path.join(PROCESSED_PATH, split_name, cls, os.path.basename(f))
                shutil.copy2(f, dest)
                summary[cls][split_name] += 1
                
    print("\n📊 Dataset Distribution Summary:")
    print(f"{'Class':<15} | {'Train':<8} | {'Val':<8} | {'Test':<8}")
    print("-" * 45)
    for cls, counts in summary.items():
        print(f"{cls:<15} | {counts['train']:<8} | {counts['val']:<8} | {counts['test']:<8}")
        
    print(f"\n✅ Data processing complete. Saved to {PROCESSED_PATH}")

if __name__ == "__main__":
    split_data()