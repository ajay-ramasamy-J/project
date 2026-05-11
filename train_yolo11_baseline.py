from ultralytics import YOLO
import torch

if __name__ == '__main__':
    print(f"CUDA Available: {torch.cuda.is_available()}")
    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")
    
    model = YOLO('models/yolo11m.pt')
    
    results = model.train(
        data='dataset/yolov11/data.yaml',
        epochs=80,
        patience=12,
        batch=20,
        imgsz=640,
        device=0,
        project='runs/baseline',
        name='yolo11m',
        save=True,
        save_period=10,
        cache=False,
        workers=4,
        verbose=True
    )
    
    print("YOLO11m Baseline Training Complete!")
