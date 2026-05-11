import os
import shutil

def cleanup_training_artifacts():
    """Remove unnecessary files from training runs, keep only essential files"""
    
    runs_dir = "runs"
    
    if not os.path.exists(runs_dir):
        print("No runs directory found.")
        return
    
    files_to_keep = ['best.pt', 'last.pt', 'results.csv', 'results.png', 
                     'confusion_matrix.png', 'confusion_matrix_normalized.png',
                     'BoxPR_curve.png', 'BoxF1_curve.png', 'BoxP_curve.png', 'BoxR_curve.png',
                     'args.yaml']
    
    total_saved = 0
    
    for root, dirs, files in os.walk(runs_dir):
        for file in files:
            if file not in files_to_keep:
                file_path = os.path.join(root, file)
                try:
                    file_size = os.path.getsize(file_path)
                    os.remove(file_path)
                    total_saved += file_size
                    print(f"Removed: {file_path}")
                except Exception as e:
                    print(f"Error removing {file_path}: {e}")
    
    total_saved_mb = total_saved / (1024 * 1024)
    print(f"\nCleanup complete! Space saved: {total_saved_mb:.2f} MB")

if __name__ == "__main__":
    print("Starting cleanup of training artifacts...")
    print("="*80)
    cleanup_training_artifacts()
