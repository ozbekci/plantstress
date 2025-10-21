"""Hızlı test scripti - Birkaç görüntü üzerinde tahmin yapar"""
from ultralytics import YOLO
from pathlib import Path
import random
import cv2

# Modeli yükle
model = YOLO('runs/classify/rgb_stress_detection/weights/best.pt')

# Orijinal veri setinden bitki türlerine göre test
dataset_dir = Path("Dataset_Total/RGB_Dataset")

# Bitki türlerini ve sağlık durumlarını tanımla
plant_folders = {
    'Custard_apple Healthy': ('Custard Apple', 'unstressed'),
    'Custurd_apple Stressed': ('Custard Apple', 'stressed'),
    'Guava Healthy': ('Guava', 'unstressed'),
    'Guava Stressed': ('Guava', 'stressed'),
    'Lemmon Healthy': ('Lemon', 'unstressed'),
    'Lemmon Stressed': ('Lemon', 'stressed'),
    'Mango Healthy': ('Mango', 'unstressed'),
    'Mango stressed': ('Mango', 'stressed'),
    'Sapodilla Healthy': ('Sapodilla', 'unstressed'),
    'Sapodilla Stressed': ('Sapodilla', 'stressed'),
}

print("=" * 80)
print("🧪 RGB MODEL - HIZLI TEST (Bitki Türlerine Göre)")
print("=" * 80)

# Her bitki türünden 2'şer örnek test et
for folder_name, (plant_type, true_class) in plant_folders.items():
    folder_path = dataset_dir / folder_name
    
    if not folder_path.exists():
        continue
    
    images = list(folder_path.glob("*.png")) + list(folder_path.glob("*.jpg"))
    
    if len(images) == 0:
        continue
    
    # Rastgele 2 görüntü seç
    test_images = random.sample(images, min(2, len(images)))
    
    print(f"\n📁 Gerçek Sınıf: {class_name.upper()}")
    print("-" * 70)
    
    correct = 0
    for img_path in test_images:
        # Görüntüyü yükle ve boyutunu al
        img = cv2.imread(str(img_path))
        if img is not None:
            h, w = img.shape[:2]
            img_info = f"{w}x{h}"
        else:
            img_info = "?"
        
        results = model.predict(source=str(img_path), verbose=False)
        
        if results and len(results) > 0:
            result = results[0]
            probs = result.probs
            pred_idx = probs.top1
            pred_class = result.names[pred_idx]
            confidence = probs.top1conf.item()
            
            # Doğru tahmin kontrolü
            is_correct = pred_class == class_name
            correct += is_correct
            
            status = "✅" if is_correct else "❌"
            print(f"{status} [{img_info:9}] {img_path.name:25} → Tahmin: {pred_class:12} (Güven: {confidence:.1%})")
    
    accuracy = (correct / len(test_images)) * 100
    print(f"\n📊 Bu sınıfta doğruluk: {correct}/{len(test_images)} ({accuracy:.1f}%)")

print("\n" + "=" * 70)
print("✅ Test tamamlandı!")
print("=" * 70)
