"""
YOLOv8 Classification - Tahmin Scripti
Eğitilmiş modeli kullanarak yeni görüntüler üzerinde stres tespiti yapar.
"""

from ultralytics import YOLO
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

def predict_single_image(model_path, image_path, save_result=True):
    """
    Tek bir görüntü üzerinde tahmin yapar.
    
    Args:
        model_path: Eğitilmiş model dosyasının yolu (best.pt)
        image_path: Tahmin yapılacak görüntünün yolu
        save_result: Sonucu kaydet (True/False)
    """
    # Modeli yükle
    model = YOLO(model_path)
    
    # Tahmin yap
    results = model.predict(
        source=image_path,
        save=save_result,
        conf=0.5,  # Confidence threshold
        show=False,  # Görüntüyü gösterme
        verbose=True
    )
    
    # Sonuçları göster
    for result in results:
        probs = result.probs  # Classification probabilities
        top1_idx = probs.top1  # En yüksek olasılıklı sınıf indeksi
        top1_conf = probs.top1conf.item()  # En yüksek olasılık değeri
        class_name = result.names[top1_idx]  # Sınıf adı
        
        print(f"\n📷 Görüntü: {image_path}")
        print(f"🏷️  Tahmin: {class_name}")
        print(f"📊 Güven: {top1_conf:.2%}")
        
        # Tüm sınıfların olasılıkları
        print(f"\n📈 Tüm Sınıf Olasılıkları:")
        for idx, prob in enumerate(probs.data.cpu().numpy()):
            print(f"   {result.names[idx]}: {prob:.2%}")
    
    return results

def predict_batch(model_path, images_dir, save_results=True):
    """
    Bir klasördeki tüm görüntüler üzerinde toplu tahmin yapar.
    
    Args:
        model_path: Eğitilmiş model dosyasının yolu
        images_dir: Görüntülerin bulunduğu klasör
        save_results: Sonuçları kaydet
    """
    # Modeli yükle
    model = YOLO(model_path)
    
    # Tahmin yap
    results = model.predict(
        source=images_dir,
        save=save_results,
        conf=0.5,
        show=False,
        verbose=True
    )
    
    # İstatistikleri topla
    predictions_summary = {"stressed": 0, "unstressed": 0}
    
    for result in results:
        probs = result.probs
        top1_idx = probs.top1
        class_name = result.names[top1_idx]
        predictions_summary[class_name] = predictions_summary.get(class_name, 0) + 1
    
    print("\n" + "=" * 60)
    print("📊 Toplu Tahmin Özeti")
    print("=" * 60)
    for class_name, count in predictions_summary.items():
        print(f"{class_name}: {count} görüntü")
    
    return results

def predict_with_visualization(model_path, image_path, output_path=None):
    """
    Tahmin sonucunu görüntü üzerine yazarak kaydeder.
    
    Args:
        model_path: Eğitilmiş model yolu
        image_path: Görüntü yolu
        output_path: Çıktı görüntüsünün kaydedileceği yer
    """
    # Modeli yükle
    model = YOLO(model_path)
    
    # Tahmin yap
    results = model.predict(source=image_path, save=False, verbose=False)
    
    # Görüntüyü yükle
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Görüntü yüklenemedi: {image_path}")
    
    # Tahmin sonucunu al
    result = results[0]
    probs = result.probs
    top1_idx = probs.top1
    top1_conf = probs.top1conf.item()
    class_name = result.names[top1_idx]
    
    # Görüntü üzerine yaz
    h, w = img.shape[:2]
    
    # Arka plan dikdörtgeni
    cv2.rectangle(img, (10, 10), (400, 120), (0, 0, 0), -1)
    cv2.rectangle(img, (10, 10), (400, 120), (255, 255, 255), 2)
    
    # Tahmin metnini yaz
    font = cv2.FONT_HERSHEY_SIMPLEX
    color = (0, 255, 0) if class_name == "unstressed" else (0, 0, 255)
    
    cv2.putText(img, f"Tahmin: {class_name.upper()}", 
                (20, 50), font, 0.8, color, 2)
    cv2.putText(img, f"Guven: {top1_conf:.2%}", 
                (20, 90), font, 0.7, (255, 255, 255), 2)
    
    # Kaydet
    if output_path is None:
        output_path = f"prediction_{Path(image_path).name}"
    
    cv2.imwrite(str(output_path), img)
    print(f"\n✅ Sonuç kaydedildi: {output_path}")
    print(f"🏷️  Tahmin: {class_name}")
    print(f"📊 Güven: {top1_conf:.2%}")
    
    return img, class_name, top1_conf

# ============================================================================
# KULLANIM ÖRNEKLERİ
# ============================================================================

if __name__ == "__main__":
    # RGB modeli ile tahmin örneği
    rgb_model = "runs/classify/rgb_stress_detection/weights/best.pt"
    
    # Thermal modeli ile tahmin örneği
    thermal_model = "runs/classify/thermal_stress_detection/weights/best.pt"
    
    # ÖRNEKLERİ AKTİF ETMEK İÇİN YORUMLARı KALDIR:
    
    # Örnek 1: Tek görüntü tahmini
    # predict_single_image(
    #     model_path=rgb_model,
    #     image_path="Dataset_Total/RGB_Dataset_split/val/stressed/example.png"
    # )
    
    # Örnek 2: Toplu tahmin (bir klasördeki tüm görüntüler)
    # predict_batch(
    #     model_path=rgb_model,
    #     images_dir="Dataset_Total/RGB_Dataset_split/val/stressed"
    # )
    
    # Örnek 3: Görselleştirmeli tahmin
    # predict_with_visualization(
    #     model_path=rgb_model,
    #     image_path="Dataset_Total/RGB_Dataset_split/val/unstressed/example.png",
    #     output_path="result_visualized.png"
    # )
    
    print("\n💡 Kullanım için yukarıdaki örneklerin yorumlarını kaldırın.")
    print("   Veya bu scripti kendi kodunuzda import edip kullanabilirsiniz:")
    print("   from predict_yolov8 import predict_single_image")
