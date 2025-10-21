"""
Kendi fotoğrafınızı test etme scripti
Kullanım: python test_my_image.py <resim_yolu>
Örnek: python test_my_image.py C:/Users/adil/Desktop/bitki.jpg
"""

from ultralytics import YOLO
import cv2
import sys
from pathlib import Path

def test_image(image_path, model_path='runs/classify/rgb_stress_detection/weights/best.pt'):
    """
    Verilen görüntü üzerinde stres tespiti yapar.
    
    Args:
        image_path: Test edilecek görüntünün yolu
        model_path: Kullanılacak modelin yolu
    """
    # Görüntü var mı kontrol et
    img_path = Path(image_path)
    if not img_path.exists():
        print(f"❌ HATA: Görüntü bulunamadı: {image_path}")
        return
    
    # Modeli yükle
    print("🔄 Model yükleniyor...")
    model = YOLO(model_path)
    
    # Görüntü bilgilerini al
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"❌ HATA: Görüntü okunamadı: {image_path}")
        return
    
    h, w = img.shape[:2]
    file_size_kb = img_path.stat().st_size / 1024
    
    print("\n" + "=" * 70)
    print("📷 GÖRÜNTÜ BİLGİLERİ")
    print("=" * 70)
    print(f"Dosya: {img_path.name}")
    print(f"Yol: {img_path.parent}")
    print(f"Boyut: {w}x{h} piksel")
    print(f"Dosya Boyutu: {file_size_kb:.1f} KB")
    
    # Tahmin yap
    print("\n🔍 Tahmin yapılıyor...")
    results = model.predict(source=str(img_path), verbose=False, save=False)
    
    if results and len(results) > 0:
        result = results[0]
        probs = result.probs
        
        # En yüksek olasılıklı tahmin
        top1_idx = probs.top1
        top1_class = result.names[top1_idx]
        top1_conf = probs.top1conf.item()
        
        # Tüm sınıf olasılıkları
        all_probs = probs.data.cpu().numpy()
        
        print("\n" + "=" * 70)
        print("🎯 TAHMİN SONUÇLARI")
        print("=" * 70)
        
        # Ana tahmin
        icon = "🌿" if top1_class == "unstressed" else "⚠️"
        durum = "SAĞLIKLI" if top1_class == "unstressed" else "STRESLİ"
        
        print(f"\n{icon} BİTKİ DURUMU: {durum}")
        print(f"📊 Güven Seviyesi: {top1_conf:.1%}")
        
        # Olasılık dağılımı
        print(f"\n📈 Detaylı Olasılıklar:")
        for idx, prob in enumerate(all_probs):
            class_name = result.names[idx]
            bar_length = int(prob * 40)
            bar = "█" * bar_length + "░" * (40 - bar_length)
            display_name = "Stresli" if class_name == "stressed" else "Sağlıklı"
            print(f"  {display_name:10}: {bar} {prob:.1%}")
        
        print("\n" + "=" * 70)
        
        # Görselleştirilmiş sonucu kaydet
        output_path = img_path.parent / f"{img_path.stem}_prediction.jpg"
        
        # Görüntü üzerine sonucu yaz
        img_annotated = img.copy()
        
        # Arka plan dikdörtgeni
        cv2.rectangle(img_annotated, (10, 10), (550, 140), (0, 0, 0), -1)
        cv2.rectangle(img_annotated, (10, 10), (550, 140), (255, 255, 255), 3)
        
        # Metin rengi
        color = (0, 255, 0) if top1_class == "unstressed" else (0, 0, 255)
        
        # Tahmin metni
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(img_annotated, f"DURUM: {durum}", 
                    (25, 55), font, 1.2, color, 3)
        cv2.putText(img_annotated, f"Guven: {top1_conf:.1%}", 
                    (25, 100), font, 0.9, (255, 255, 255), 2)
        
        # Kaydet
        cv2.imwrite(str(output_path), img_annotated)
        print(f"💾 Sonuç kaydedildi: {output_path}")
        
        # Pencerede göster (isteğe bağlı)
        try:
            cv2.imshow('Tahmin Sonucu', img_annotated)
            print("\n⌨️  Pencereyi kapatmak için herhangi bir tuşa basın...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except:
            print("ℹ️  Görüntü penceresi açılamadı (sonuç dosyaya kaydedildi)")
        
        return top1_class, top1_conf
    
    else:
        print("❌ Tahmin yapılamadı!")
        return None, None


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("🌿 BİTKİ STRES TESPİT SİSTEMİ")
    print("=" * 70)
    
    # Komut satırından argüman al
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    else:
        # Argüman yoksa kullanıcıdan al
        print("\n📁 Test edilecek görüntünün tam yolunu girin:")
        print("   Örnek: C:/Users/adil/Desktop/bitki.jpg")
        print("   Veya dosyayı sürükle-bırak yapabilirsiniz\n")
        image_path = input("Görüntü yolu: ").strip().strip('"')
    
    if image_path:
        test_image(image_path)
    else:
        print("❌ Görüntü yolu girilmedi!")
        print("\nKullanım: python test_my_image.py <resim_yolu>")
        print("Örnek: python test_my_image.py C:/plantstres/test.jpg")
