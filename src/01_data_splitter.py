import os
import shutil
import random
import cv2

CLASSES = ['Sitting', 'Standing Still', 'Walking', 'Walking While Using Phone']
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root

def split_dataset(raw_dir, output_dir, train_ratio=0.7, val_ratio=0.2, test_ratio=0.1):
    random.seed(42)
    
    for split in ['train', 'val', 'test']:
        for cls in CLASSES:
            os.makedirs(os.path.join(output_dir, split, cls), exist_ok=True)
    
    for cls in CLASSES:
        class_path = os.path.join(raw_dir, cls)
        if not os.path.exists(class_path):
            print(f"Folder not found: {class_path}")
            continue
        
        videos = [f for f in os.listdir(class_path) 
                  if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))]
        
        random.shuffle(videos)
        n = len(videos)
        
        train_end = int(n * train_ratio)
        val_end = train_end + int(n * val_ratio)
        
        train_vids = videos[:train_end]
        val_vids = videos[train_end:val_end]
        test_vids = videos[val_end:]
        
        print(f"{cls}: Total={n}, Train={len(train_vids)}, Val={len(val_vids)}, Test={len(test_vids)}")
        
        for split, vids in [('train', train_vids), ('val', val_vids), ('test', test_vids)]:
            for vid in vids:
                src = os.path.join(class_path, vid)
                dst = os.path.join(output_dir, split, cls, vid)
                try:
                    if not os.path.exists(dst):
                        shutil.copy(src, dst)
                except Exception as e:
                    print(f"  [Warning] Could not copy {vid}: {e}")
    
    print("Splitting complete.")

def extract_frames(video_path, output_dir, frame_rate=5, img_size=(224, 224)):
    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"  Warning: Could not open {video_path}")
        return 0
        
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0: fps = 30
    frame_interval = max(1, int(fps / frame_rate))
    
    frame_count = 0
    saved_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_count % frame_interval == 0:
            frame_resized = cv2.resize(frame, img_size)
            frame_path = os.path.join(output_dir, f"frame_{saved_count:04d}.jpg")
            cv2.imwrite(frame_path, frame_resized)
            saved_count += 1
        
        frame_count += 1
    
    cap.release()
    return saved_count

def process_all_videos(videos_dir, frames_dir, frame_rate=5):
    for split in ['train', 'val', 'test']:
        split_dir = os.path.join(videos_dir, split)
        if not os.path.exists(split_dir): continue
        
        for cls in CLASSES:
            cls_dir = os.path.join(split_dir, cls)
            if not os.path.exists(cls_dir): continue
            
            videos = [f for f in os.listdir(cls_dir) if f.lower().endswith(('.mp4', '.avi', '.mov'))]
            
            for video in videos:
                video_path = os.path.join(cls_dir, video)
                output_dir = os.path.join(frames_dir, split, cls, os.path.splitext(video)[0])
                
                count = extract_frames(video_path, output_dir, frame_rate)
                print(f"  {split}/{cls}/{video}: {count} frames extracted")

if __name__ == "__main__":
    print("Step 1: Splitting Dataset...")
    split_dataset(
        raw_dir=os.path.join(PROJECT_DIR, 'data', 'raw'),
        output_dir=os.path.join(PROJECT_DIR, 'data', 'split')
    )
    
    print("\nStep 2: Extracting Frames (This may take a while)...")
    process_all_videos(
        videos_dir=os.path.join(PROJECT_DIR, 'data', 'split'),
        frames_dir=os.path.join(PROJECT_DIR, 'data', 'frames')
    )
    
    print("\nDone!")