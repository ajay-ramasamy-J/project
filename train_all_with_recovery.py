import subprocess
import time
import os
from datetime import datetime

def train_with_recovery(script_name, model_name, max_retries=3):
    """Train with automatic crash recovery"""
    
    retry_count = 0
    
    while retry_count < max_retries:
        try:
            print(f"\n{'='*80}")
            print(f"Training: {model_name}")
            print(f"Attempt: {retry_count + 1}/{max_retries}")
            print(f"Time: {datetime.now()}")
            print(f"{'='*80}\n")
            
            # Run training
            result = subprocess.run(
                ["python", script_name],
                capture_output=False,
                text=True,
                check=True
            )
            
            # If successful, break
            print(f"\n✓ {model_name} completed successfully!")
            return True
            
        except subprocess.CalledProcessError as e:
            retry_count += 1
            print(f"\n✗ {model_name} crashed! (Attempt {retry_count}/{max_retries})")
            print(f"Error: {e}")
            
            if retry_count < max_retries:
                print(f"Retrying in 30 seconds...")
                time.sleep(30)
            else:
                print(f"Max retries reached. Moving to next model.")
                return False
                
        except KeyboardInterrupt:
            print(f"\n\nTraining interrupted by user.")
            return False

# Training queue
training_queue = [
    ("train_yolo11_weighted.py", "YOLO11m Weighted"),
    ("train_yolo26_baseline.py", "YOLO26m Baseline"),
    ("train_yolo26_weighted.py", "YOLO26m Weighted"),
    ("train_yolov8_baseline.py", "YOLOv8m Baseline"),
    ("train_yolov8_weighted.py", "YOLOv8m Weighted"),
    ("train_yolov9_baseline.py", "YOLOv9m Baseline"),
    ("train_yolov9_weighted.py", "YOLOv9m Weighted"),
]

# Log file
log_file = "training_recovery_log.txt"

with open(log_file, "w") as f:
    f.write(f"Training Started: {datetime.now()}\n")
    f.write("="*80 + "\n\n")

print("="*80)
print("TRAINING WITH AUTO-RECOVERY")
print("="*80)
print("\nThis script will automatically retry if training crashes.")
print("Press Ctrl+C to stop.\n")

completed = []
failed = []

for idx, (script, name) in enumerate(training_queue, 1):
    print(f"\n[{idx}/8] Starting: {name}")
    
    success = train_with_recovery(script, name, max_retries=3)
    
    with open(log_file, "a") as f:
        status = "COMPLETED" if success else "FAILED"
        f.write(f"[{idx}/8] {name} - {status}: {datetime.now()}\n")
    
    if success:
        completed.append(name)
    else:
        failed.append(name)

# Final summary
print(f"\n{'='*80}")
print("TRAINING SUMMARY")
print(f"{'='*80}")
print(f"\nCompleted ({len(completed)}/8):")
for model in completed:
    print(f"  ✓ {model}")

if failed:
    print(f"\nFailed ({len(failed)}/8):")
    for model in failed:
        print(f"  ✗ {model}")

print(f"\nLog saved to: {log_file}")
print(f"{'='*80}\n")

with open(log_file, "a") as f:
    f.write(f"\nTraining Finished: {datetime.now()}\n")
    f.write(f"Completed: {len(completed)}/8\n")
    f.write(f"Failed: {len(failed)}/8\n")
