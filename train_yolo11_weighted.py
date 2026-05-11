from ultralytics import YOLO
import torch

if __name__ == '__main__':
    print(f"CUDA Available: {torch.cuda.is_available()}")
    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")
    
    model = YOLO('models/yolo11m.pt')
    
    # Note: YOLO doesn't support cls_weight directly
    # Weighted training uses box loss weighting instead
    results = model.train(
        data='dataset/yolov11/data.yaml',
        epochs=50,
        patience=12,
        batch=20,
        imgsz=640,
        device=0,
        project='runs/weighted',
        name='yolo11m',
        save=True,
        save_period=10,
        cache=False,
        workers=4,
        box=10.0,  # Increased box loss weight (default 7.5)
        cls=0.75,  # Increased class loss weight (default 0.5)
        dfl=2.0,   # Increased DFL loss weight (default 1.5)
        verbose=True
    )
    
    print("YOLO11m Weighted Training Complete!")
