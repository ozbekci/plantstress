# 🌿 YOLOv8 Bitki Stres Tespiti Projesi

Bu proje, RGB ve termal (IR) görüntüleri kullanarak bitkilerdeki stres durumunu tespit etmek için YOLOv8 classification modelini kullanır.

## 📁 Proje Yapısı

```
plantstres/
├── Dataset_Total/
│   ├── RGB_Dataset/              # Orijinal RGB görüntüleri
│   ├── Thermal_Dataset/          # Orijinal termal görüntüleri
│   ├── RGB_Dataset_split/        # Bölünmüş RGB veri seti
│   │   ├── train/
│   │   │   ├── stressed/
│   │   │   └── unstressed/
│   │   └── val/
│   │       ├── stressed/
│   │       └── unstressed/
│   └── Thermal_Dataset_split/    # Bölünmüş termal veri seti
│       ├── train/
│       └── val/
├── runs/                         # Eğitim sonuçları
│   └── classify/
│       ├── rgb_stress_detection/
│       └── thermal_stress_detection/
├── evaluation_results/           # Model değerlendirme sonuçları
├── split_dataset.py             # Veri seti bölme scripti
├── train_yolov8_rgb.py          # RGB model eğitimi
├── train_yolov8_thermal.py      # Termal model eğitimi
├── predict_yolov8.py            # Tahmin scripti
├── evaluate_yolov8.py           # Model değerlendirme
└── requirements.txt             # Gerekli paketler
```

## 🚀 Kurulum

### 1. Python Ortamını Hazırlama

```powershell
# Sanal ortam oluştur (önerilen)
python -m venv venv

# Sanal ortamı aktifleştir
.\venv\Scripts\Activate.ps1

# Gerekli paketleri yükle
pip install -r requirements.txt
```

### 2. CUDA Kurulumu (GPU İçin - İsteğe Bağlı)

GPU kullanmak istiyorsanız PyTorch'u CUDA desteğiyle kurun:

```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

## 📊 Veri Seti Hazırlama

### Veri Setini Bölme (Train/Val)

```powershell
python split_dataset.py
```

Bu script:
- `Dataset_Total/RGB_Dataset` ve `Thermal_Dataset` klasörlerini okur
- Sağlıklı (healthy) ve stresli (stressed) bitkileri ayırır
- %80 train, %20 validation olarak böler
- YOLOv8 classification formatında organize eder

**Çıktı:**
```
stressed: train=864  val=216  total=1080
unstressed: train=849  val=213  total=1062
```

## 🎓 Model Eğitimi

### RGB Model Eğitimi

```powershell
python train_yolov8_rgb.py
```

**Parametreler:**
- Model: YOLOv8n-cls (nano - hızlı ve hafif)
- Epochs: 100
- Image Size: 224x224
- Batch Size: 32
- Early Stopping: 15 epoch patience

**Çıktı:**
- En iyi model: `runs/classify/rgb_stress_detection/weights/best.pt`
- Son model: `runs/classify/rgb_stress_detection/weights/last.pt`
- Eğitim grafikleri: `runs/classify/rgb_stress_detection/`

### Termal Model Eğitimi

```powershell
python train_yolov8_thermal.py
```

Parametreler RGB ile aynıdır, sadece veri seti farklıdır.

**Çıktı:**
- En iyi model: `runs/classify/thermal_stress_detection/weights/best.pt`

### Eğitim Parametrelerini Değiştirme

Scriptlerdeki şu parametreleri düzenleyebilirsiniz:

```python
results = model.train(
    epochs=100,        # Epoch sayısını artır/azalt
    imgsz=224,         # Görüntü boyutu (224, 320, 416, 640)
    batch=32,          # Batch size (GPU'nuza göre ayarlayın)
    device='0',        # '0' = GPU, 'cpu' = CPU
    optimizer='auto',  # 'SGD', 'Adam', 'AdamW'
)
```

**Model Boyutları:**
- `yolov8n-cls.pt` - Nano (en hızlı, en küçük)
- `yolov8s-cls.pt` - Small
- `yolov8m-cls.pt` - Medium
- `yolov8l-cls.pt` - Large (en yavaş, en doğru)

## 🔮 Tahmin Yapma

### Tek Görüntü Tahmini

```python
from predict_yolov8 import predict_single_image

predict_single_image(
    model_path="runs/classify/rgb_stress_detection/weights/best.pt",
    image_path="test_image.png"
)
```

### Toplu Tahmin

```python
from predict_yolov8 import predict_batch

predict_batch(
    model_path="runs/classify/rgb_stress_detection/weights/best.pt",
    images_dir="Dataset_Total/RGB_Dataset_split/val/stressed"
)
```

### Görselleştirmeli Tahmin

```python
from predict_yolov8 import predict_with_visualization

predict_with_visualization(
    model_path="runs/classify/rgb_stress_detection/weights/best.pt",
    image_path="test_image.png",
    output_path="result_visualized.png"
)
```

## 📈 Model Değerlendirme

### Detaylı Değerlendirme

```powershell
python evaluate_yolov8.py
```

Bu script şunları yapar:
1. RGB ve Termal modelleri ayrı ayrı değerlendirir
2. Confusion matrix oluşturur
3. Classification report (precision, recall, F1-score) üretir
4. İki modeli karşılaştırır
5. Tüm sonuçları `evaluation_results/` klasörüne kaydeder

**Çıktı Dosyaları:**
```
evaluation_results/
├── rgb/
│   ├── metrics.json
│   ├── confusion_matrix.png
│   └── classification_report.txt
├── thermal/
│   ├── metrics.json
│   ├── confusion_matrix.png
│   └── classification_report.txt
└── model_comparison.png
```

## 📊 Eğitim Sonuçlarını İzleme

### TensorBoard ile İzleme

```powershell
tensorboard --logdir runs/classify
```

Tarayıcınızda `http://localhost:6006` adresine gidin.

### Manuel İnceleme

Eğitim sonuçları şu klasörlerde saklanır:
```
runs/classify/rgb_stress_detection/
├── weights/
│   ├── best.pt          # En iyi model
│   └── last.pt          # Son epoch modeli
├── confusion_matrix.png # Confusion matrix
├── results.csv          # Epoch başı metrikler
├── results.png          # Eğitim grafikleri
└── val_batch0_labels.jpg # Validation örnekleri
```

## 🎯 Kullanım Senaryoları

### Senaryo 1: Hızlı Test (CPU)

```powershell
# Küçük batch size ve düşük epoch
# train_yolov8_rgb.py içinde:
# epochs=20, batch=8, device='cpu'
python train_yolov8_rgb.py
```

### Senaryo 2: Yüksek Doğruluk (GPU)

```powershell
# Büyük model ve daha fazla epoch
# yolov8m-cls.pt veya yolov8l-cls.pt kullanın
# epochs=150, batch=64, patience=20
python train_yolov8_rgb.py
```

### Senaryo 3: Transfer Learning (Önceden Eğitilmiş Model)

```python
# Kendi eğittiğiniz bir modelden devam etme
model = YOLO('runs/classify/rgb_stress_detection/weights/best.pt')
results = model.train(
    data='Dataset_Total/RGB_Dataset_split',
    epochs=50,  # Ek eğitim
    resume=True  # Kaldığınız yerden devam
)
```

## 🐛 Sorun Giderme

### CUDA Bulunamadı Hatası

```powershell
# PyTorch CUDA versiyonunu kontrol edin
python -c "import torch; print(torch.cuda.is_available())"

# False ise CUDA destekli PyTorch kurun
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Out of Memory Hatası

```python
# Batch size'ı düşürün
batch=16  # veya 8, 4

# veya görüntü boyutunu küçültün
imgsz=128  # veya 160
```

### Eğitim Çok Yavaş

```python
# Workers sayısını artırın
workers=16

# Mixed precision kullanın (GPU için)
amp=True
```

## 📝 Notlar

- **Veri Artırma**: YOLOv8 otomatik olarak veri artırma (augmentation) uygular
- **Early Stopping**: Model validation accuracy'si artmayı bıraktığında otomatik durur
- **Checkpoint**: Her epoch sonunda model kaydedilir
- **Reproducibility**: `seed=42` ile aynı sonuçları tekrar üretebilirsiniz

## 📚 Ek Kaynaklar

- [YOLOv8 Dokümantasyonu](https://docs.ultralytics.com/)
- [YOLOv8 Classification](https://docs.ultralytics.com/tasks/classify/)
- [Model Export (ONNX, TensorRT)](https://docs.ultralytics.com/modes/export/)

## 🤝 Katkıda Bulunma

Sorularınız veya önerileriniz için issue açabilirsiniz.

## 📄 Lisans

Bu proje eğitim amaçlıdır.

---

**İyi eğitimler! 🚀**
