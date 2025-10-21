"""
YOLOv8 Classification - Thermal Dataset Eğitim Scripti
Bitki stres tespiti için termal (IR) görüntüleri kullanarak model eğitir.
"""

from ultralytics import YOLO
import os
from pathlib import Path

def train_thermal_model():
    """Thermal veri seti ile YOLOv8 classification modelini eğitir."""
    
    # Veri seti yolları
    data_root = Path("Dataset_Total/Thermal_Dataset_split")
    train_dir = data_root / "train"
    val_dir = data_root / "val"
    
    # Veri seti kontrolü
    if not train_dir.exists():
        raise FileNotFoundError(f"Train klasörü bulunamadı: {train_dir}")
    if not val_dir.exists():
        raise FileNotFoundError(f"Val klasörü bulunamadı: {val_dir}")
    
    print("=" * 60)
    print("🌡️ YOLOv8 Thermal Bitki Stres Tespiti Eğitimi")
    print("=" * 60)
    print(f"Train klasörü: {train_dir}")
    print(f"Val klasörü: {val_dir}")
    
    # YOLOv8 modelini yükle (classification için yolov8n-cls)
    model = YOLO('yolov8n-cls.pt')  # Nano model
    
    # Eğitim parametreleri
    results = model.train(
        data=str(data_root),              # Veri seti kök klasörü
        epochs=100,                        # Epoch sayısı
        imgsz=224,                         # Görüntü boyutu
        batch=32,                          # Batch size (GPU için optimize edildi)
        patience=15,                       # Early stopping patience
        save=True,                         # Model kaydetme
        project='runs/classify',           # Sonuçların kaydedileceği klasör
        name='thermal_stress_detection',  # Bu eğitimin adı
        exist_ok=True,                     # Varolan klasörü kullan
        pretrained=True,                   # Pretrained ağırlıkları kullan
        optimizer='auto',                  # Optimizer
        verbose=True,                      # Detaylı çıktı
        seed=42,                           # Reproducibility
        deterministic=True,                # Deterministic mode
        single_cls=False,                  # Multi-class classification
        device='0',                        # GPU kullan (CPU için 'cpu' yazın)
        workers=8,                         # Data loader workers
        plots=True,                        # Training plots
    )
    
    print("\n" + "=" * 60)
    print("✅ Thermal Model Eğitimi Tamamlandı!")
    print("=" * 60)
    print(f"En iyi model: runs/classify/thermal_stress_detection/weights/best.pt")
    print(f"Son model: runs/classify/thermal_stress_detection/weights/last.pt")
    print(f"Sonuçlar: runs/classify/thermal_stress_detection/")
    
    # Validation seti üzerinde değerlendirme
    print("\n📊 Validation seti üzerinde değerlendirme yapılıyor...")
    metrics = model.val()
    
    print(f"\nTop-1 Accuracy: {metrics.top1:.4f}")
    print(f"Top-5 Accuracy: {metrics.top5:.4f}")
    
    return model, results

if __name__ == "__main__":
    try:
        model, results = train_thermal_model()
        print("\n🎉 İşlem başarıyla tamamlandı!")
    except Exception as e:
        print(f"\n❌ Hata oluştu: {str(e)}")
        raise
