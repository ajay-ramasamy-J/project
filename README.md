# PPE Object Detection Model Training

Personal Protective Equipment (PPE) detection using YOLO models (YOLOv8, YOLOv9, YOLO11, YOLO26) with baseline and weighted loss training.

## 🎯 Project Overview

This project trains and compares multiple YOLO architectures for detecting Personal Protective Equipment (PPE) and safety violations in workplace environments.

### Detected Classes (14):
- Fall-Detected
- Gloves, Goggles, Hardhat, Mask, Safety Vest
- NO-Gloves, NO-Goggles, NO-Hardhat, NO-Mask, NO-Safety Vest
- Person, Ladder, Safety Cone

## 🚀 Quick Start

### Prerequisites
```bash
pip install ultralytics torch torchvision
```

### Training

**Train all models:**
```bash
python train_all_with_recovery.py
```

**Train individual models:**
```bash
python train_yolo11_baseline.py
python train_yolo11_weighted.py
python train_yolo26_baseline.py
python train_yolo26_weighted.py
python train_yolov8_baseline.py
python train_yolov8_weighted.py
python train_yolov9_baseline.py
python train_yolov9_weighted.py
```

### Monitor Training
```bash
python monitor_gpu.py
```

## 📊 Training Configuration

### Hardware Requirements
- **GPU**: NVIDIA RTX 3060 (12GB VRAM) or better
- **RAM**: 16GB minimum
- **Storage**: 50GB free space

### Training Parameters
- **Epochs**: 80 (with early stopping)
- **Patience**: 12-15 epochs
- **Batch Size**: 20
- **Image Size**: 640x640
- **Workers**: 4
- **Optimizer**: Auto (AdamW/SGD)

### Baseline vs Weighted Training

**Baseline:**
- Standard loss weights (box=7.5, cls=0.5, dfl=1.5)

**Weighted:**
- Increased loss weights (box=10.0, cls=0.75, dfl=2.0)
- Better focus on hard examples
- Improved detection accuracy

## 📈 Expected Results

### Performance Targets
- **mAP50**: 0.78-0.80 (78-80%)
- **mAP50-95**: 0.50-0.52 (50-52%)
- **Precision**: 0.70-0.75
- **Recall**: 0.82-0.85

### Training Time (RTX 3060)
| Model | Baseline | Weighted | Total |
|-------|----------|----------|-------|
| YOLO11m | ~12h | ~12h | 24h |
| YOLO26m | ~14h | ~14h | 28h |
| YOLOv8m | ~17h | ~17h | 34h |
| YOLOv9m | ~19h | ~19h | 38h |
| **Total** | | | **~124h (5 days)** |

## 🗂️ Project Structure

```
ppe_object_detection/
├── train_yolo11_baseline.py      # YOLO11m baseline training
├── train_yolo11_weighted.py      # YOLO11m weighted training
├── train_yolo26_baseline.py      # YOLO26m baseline training
├── train_yolo26_weighted.py      # YOLO26m weighted training
├── train_yolov8_baseline.py      # YOLOv8m baseline training
├── train_yolov8_weighted.py      # YOLOv8m weighted training
├── train_yolov9_baseline.py      # YOLOv9m baseline training
├── train_yolov9_weighted.py      # YOLOv9m weighted training
├── train_all_with_recovery.py    # Master training script with auto-recovery
├── monitor_gpu.py                # GPU monitoring utility
├── cleanup_artifacts.py          # Cleanup unnecessary training files
└── README.md                     # This file
```

## 🛠️ Utilities

### Auto-Recovery Training
The `train_all_with_recovery.py` script includes:
- Automatic retry on crash (3 attempts)
- Progress logging
- Continues to next model if one fails
- Final summary report

### GPU Monitoring
Real-time monitoring of:
- GPU utilization
- Memory usage
- Temperature
- Training speed

### Cleanup
Remove unnecessary training artifacts while keeping:
- best.pt (best model)
- last.pt (last epoch)
- results.csv (metrics)
- Confusion matrices
- Training curves

## 📝 Training Logs

All training progress is logged to:
- `training_recovery_log.txt` - Master log with timestamps
- Individual model logs in `runs/` directory

## 🔧 Troubleshooting

### Out of Memory Error
Reduce batch size in training scripts:
```python
batch=20  →  batch=16
```

### Training Crashes
The auto-recovery script automatically retries. If issues persist:
1. Check GPU temperature (< 85°C)
2. Verify disk space (> 30GB free)
3. Close other GPU applications

### Resume Training
Training automatically resumes from last checkpoint if interrupted.

## 📊 Model Outputs

After training, models are saved in:
```
runs/
├── baseline/
│   ├── yolo11m/weights/best.pt
│   ├── yolo26m/weights/best.pt
│   ├── yolov8m/weights/best.pt
│   └── yolov9m/weights/best.pt
└── weighted/
    ├── yolo11m/weights/best.pt
    ├── yolo26m/weights/best.pt
    ├── yolov8m/weights/best.pt
    └── yolov9m/weights/best.pt
```

## 🎓 Dataset

**Source**: Roboflow Universe - Personal Protective Equipment Combined Model v8
**License**: CC BY 4.0
**Size**: 
- Training: 30,765 images
- Validation: 8,813 images
- Test: Available

**Note**: Dataset not included in repository. Download separately.

## 📄 License

This project uses the CC BY 4.0 licensed dataset from Roboflow Universe.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📧 Contact

For questions or issues, please open an issue on GitHub.

## 🙏 Acknowledgments

- Ultralytics YOLO team
- Roboflow for the dataset
- PyTorch team

---

**Last Updated**: 2026-05-07
**Status**: Active Development
