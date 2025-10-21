"""Farklı türde görüntüleri test etme - Model davranışını görmek için"""
from ultralytics import YOLO
import numpy as np
import cv2
from pathlib import Path

model = YOLO('runs/classify/rgb_stress_detection/weights/best.pt')

print("=" * 70)
print("🧪 MODEL DAVRANIŞI TESTİ - Bitki Olmayan Görüntüler")
print("=" * 70)

# Test için yapay görüntüler oluştur
test_cases = []

# 1. Saf yeşil görüntü
green_img = np.zeros((500, 500, 3), dtype=np.uint8)
green_img[:, :] = (0, 200, 0)  # Yeşil
cv2.imwrite("temp_green.jpg", green_img)
test_cases.append(("Saf Yeşil (Sağlıklı bitki rengi gibi)", "temp_green.jpg"))

# 2. Sarımsı/Kahverengi (Stresli bitki rengi gibi)
brown_img = np.zeros((500, 500, 3), dtype=np.uint8)
brown_img[:, :] = (50, 150, 200)  # Sarımsı
cv2.imwrite("temp_brown.jpg", brown_img)
test_cases.append(("Sarımsı/Kahve (Stresli bitki rengi gibi)", "temp_brown.jpg"))

# 3. Mavi görüntü (Bitki rengi değil)
blue_img = np.zeros((500, 500, 3), dtype=np.uint8)
blue_img[:, :] = (255, 0, 0)  # Mavi
cv2.imwrite("temp_blue.jpg", blue_img)
test_cases.append(("Saf Mavi (Bitki ile alakasız)", "temp_blue.jpg"))

# 4. Kırmızı görüntü
red_img = np.zeros((500, 500, 3), dtype=np.uint8)
red_img[:, :] = (0, 0, 255)  # Kırmızı
cv2.imwrite("temp_red.jpg", red_img)
test_cases.append(("Saf Kırmızı (Bitki ile alakasız)", "temp_red.jpg"))

# 5. Siyah görüntü
black_img = np.zeros((500, 500, 3), dtype=np.uint8)
cv2.imwrite("temp_black.jpg", black_img)
test_cases.append(("Siyah (Karanlık)", "temp_black.jpg"))

# 6. Beyaz görüntü
white_img = np.ones((500, 500, 3), dtype=np.uint8) * 255
cv2.imwrite("temp_white.jpg", white_img)
test_cases.append(("Beyaz (Aşırı aydınlık)", "temp_white.jpg"))

print("\nFarklı renklerde düz görüntüler test ediliyor...\n")

for desc, img_path in test_cases:
    results = model.predict(source=img_path, verbose=False)
    
    if results and len(results) > 0:
        result = results[0]
        probs = result.probs
        pred_idx = probs.top1
        pred_class = result.names[pred_idx]
        confidence = probs.top1conf.item()
        
        # Her iki sınıfın olasılıkları
        all_probs = probs.data.cpu().numpy()
        stressed_prob = all_probs[0] if result.names[0] == "stressed" else all_probs[1]
        unstressed_prob = all_probs[1] if result.names[1] == "unstressed" else all_probs[0]
        
        icon = "⚠️" if pred_class == "stressed" else "✅"
        
        print(f"{icon} {desc:40}")
        print(f"   Tahmin: {pred_class:12} ({confidence:.1%})")
        print(f"   Stresli: {stressed_prob:.1%} | Sağlıklı: {unstressed_prob:.1%}")
        print()

# Geçici dosyaları temizle
for _, img_path in test_cases:
    Path(img_path).unlink(missing_ok=True)

print("=" * 70)
print("💡 SONUÇ:")
print("   Model bitki olmayan görüntülerde de tahmin yapar,")
print("   ancak sonuçlar anlamsızdır çünkü model sadece")
print("   bitki yaprakları için eğitilmiştir.")
print("=" * 70)
