from ultralytics import YOLO
import torch

if __name__ == '__main__':
    print(f"CUDA Available: {torch.cuda.is_available()}")
    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")
    
    model = YOLO('models/yolov9m.pt')
    
    results = model.train(
        data='dataset/yolov9/data.yaml',
        epochs=50,
        patience=15,
        batch=20,
        imgsz=640,
        device=0,
        project='runs/baseline',
        name='yolov9m',
        save=True,
        save_period=10,
        cache=False,
        workers=4,
        verbose=True
    )
    
    print("YOLOv9m Baseline Training Complete!")
