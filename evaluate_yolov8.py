"""
YOLOv8 Classification - Model Değerlendirme ve Metrikler
Eğitilmiş modelin detaylı performans analizini yapar.
"""

from ultralytics import YOLO
from pathlib import Path
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np

def evaluate_model(model_path, val_data_path, save_dir="evaluation_results"):
    """
    Modeli validation seti üzerinde detaylı değerlendirir.
    
    Args:
        model_path: Eğitilmiş model dosyasının yolu
        val_data_path: Validation veri setinin kök klasörü
        save_dir: Sonuçların kaydedileceği klasör
    """
    # Modeli yükle
    print("=" * 60)
    print("📊 Model Değerlendirmesi Başlatılıyor...")
    print("=" * 60)
    
    model = YOLO(model_path)
    
    # Validation
    print("\n1️⃣  Validation metrikleri hesaplanıyor...")
    metrics = model.val(data=val_data_path)
    
    print(f"\n✅ Validation Sonuçları:")
    print(f"   Top-1 Accuracy: {metrics.top1:.4f}")
    print(f"   Top-5 Accuracy: {metrics.top5:.4f}")
    
    # Sonuç klasörünü oluştur
    save_path = Path(save_dir)
    save_path.mkdir(exist_ok=True, parents=True)
    
    # Metrikleri JSON olarak kaydet
    metrics_dict = {
        "top1_accuracy": float(metrics.top1),
        "top5_accuracy": float(metrics.top5),
    }
    
    with open(save_path / "metrics.json", "w") as f:
        json.dump(metrics_dict, f, indent=4)
    
    print(f"\n💾 Metrikler kaydedildi: {save_path / 'metrics.json'}")
    
    return metrics

def create_confusion_matrix(model_path, val_dir, class_names=None, save_path="confusion_matrix.png"):
    """
    Confusion matrix oluşturur ve kaydeder.
    
    Args:
        model_path: Model yolu
        val_dir: Validation klasörü (stressed ve unstressed alt klasörleri içeren)
        class_names: Sınıf isimleri listesi
        save_path: Confusion matrix'in kaydedileceği yer
    """
    print("\n2️⃣  Confusion Matrix oluşturuluyor...")
    
    model = YOLO(model_path)
    val_path = Path(val_dir)
    
    if class_names is None:
        class_names = ['stressed', 'unstressed']
    
    y_true = []
    y_pred = []
    
    # Her sınıf için tahmin yap
    for class_idx, class_name in enumerate(class_names):
        class_dir = val_path / class_name
        if not class_dir.exists():
            print(f"⚠️  Uyarı: {class_dir} bulunamadı, atlanıyor.")
            continue
        
        image_files = list(class_dir.glob("*.png")) + list(class_dir.glob("*.jpg"))
        
        for img_path in image_files:
            results = model.predict(source=str(img_path), verbose=False)
            
            if results and len(results) > 0:
                pred_idx = results[0].probs.top1
                y_true.append(class_idx)
                y_pred.append(pred_idx)
    
    # Confusion matrix hesapla
    cm = confusion_matrix(y_true, y_pred)
    
    # Görselleştir
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Count'})
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Confusion Matrix kaydedildi: {save_path}")
    
    # Classification report
    report = classification_report(y_true, y_pred, target_names=class_names)
    print("\n📈 Classification Report:")
    print(report)
    
    # Report'u dosyaya kaydet
    report_path = Path(save_path).parent / "classification_report.txt"
    with open(report_path, "w") as f:
        f.write(report)
    print(f"💾 Classification Report kaydedildi: {report_path}")
    
    return cm, report

def compare_models(rgb_model_path, thermal_model_path, rgb_val_path, thermal_val_path):
    """
    RGB ve Thermal modellerinin performansını karşılaştırır.
    
    Args:
        rgb_model_path: RGB model yolu
        thermal_model_path: Thermal model yolu
        rgb_val_path: RGB validation yolu
        thermal_val_path: Thermal validation yolu
    """
    print("\n3️⃣  Model Karşılaştırması yapılıyor...")
    
    # RGB modeli değerlendir
    print("\n📷 RGB Model:")
    rgb_model = YOLO(rgb_model_path)
    rgb_metrics = rgb_model.val(data=rgb_val_path)
    
    # Thermal modeli değerlendir
    print("\n🌡️  Thermal Model:")
    thermal_model = YOLO(thermal_model_path)
    thermal_metrics = thermal_model.val(data=thermal_val_path)
    
    # Karşılaştırma tablosu
    print("\n" + "=" * 60)
    print("📊 MODEL KARŞILAŞTIRMASI")
    print("=" * 60)
    print(f"{'Metrik':<30} {'RGB':<15} {'Thermal':<15}")
    print("-" * 60)
    print(f"{'Top-1 Accuracy':<30} {rgb_metrics.top1:<15.4f} {thermal_metrics.top1:<15.4f}")
    print(f"{'Top-5 Accuracy':<30} {rgb_metrics.top5:<15.4f} {thermal_metrics.top5:<15.4f}")
    print("=" * 60)
    
    # Görselleştirme
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))
    
    metrics_names = ['Top-1 Accuracy', 'Top-5 Accuracy']
    rgb_values = [rgb_metrics.top1, rgb_metrics.top5]
    thermal_values = [thermal_metrics.top1, thermal_metrics.top5]
    
    x = np.arange(len(metrics_names))
    width = 0.35
    
    ax[0].bar(x - width/2, rgb_values, width, label='RGB', color='#2ecc71')
    ax[0].bar(x + width/2, thermal_values, width, label='Thermal', color='#e74c3c')
    ax[0].set_ylabel('Accuracy', fontweight='bold')
    ax[0].set_title('Model Performance Comparison', fontweight='bold')
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(metrics_names)
    ax[0].legend()
    ax[0].grid(axis='y', alpha=0.3)
    
    # İkinci grafik: Bar chart yan yana
    models = ['RGB', 'Thermal']
    top1_values = [rgb_metrics.top1, thermal_metrics.top1]
    
    ax[1].barh(models, top1_values, color=['#2ecc71', '#e74c3c'])
    ax[1].set_xlabel('Top-1 Accuracy', fontweight='bold')
    ax[1].set_title('Top-1 Accuracy Comparison', fontweight='bold')
    ax[1].set_xlim(0, 1)
    ax[1].grid(axis='x', alpha=0.3)
    
    # Değerleri çubukların üzerine yaz
    for i, v in enumerate(top1_values):
        ax[1].text(v + 0.01, i, f'{v:.4f}', va='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('evaluation_results/model_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Karşılaştırma grafiği kaydedildi: evaluation_results/model_comparison.png")
    
    return rgb_metrics, thermal_metrics

# ============================================================================
# ANA PROGRAM
# ============================================================================

if __name__ == "__main__":
    print("🚀 YOLOv8 Model Değerlendirme Scripti\n")
    
    # Model yolları
    rgb_model = "runs/classify/rgb_stress_detection/weights/best.pt"
    thermal_model = "runs/classify/thermal_stress_detection/weights/best.pt"
    
    # Validation veri yolları
    rgb_val = "Dataset_Total/RGB_Dataset_split"
    thermal_val = "Dataset_Total/Thermal_Dataset_split"
    
    try:
        # RGB model değerlendirmesi
        print("\n" + "="*60)
        print("📷 RGB MODEL DEĞERLENDİRMESİ")
        print("="*60)
        evaluate_model(rgb_model, rgb_val, "evaluation_results/rgb")
        create_confusion_matrix(
            rgb_model, 
            "Dataset_Total/RGB_Dataset_split/val",
            save_path="evaluation_results/rgb/confusion_matrix.png"
        )
        
        # Thermal model değerlendirmesi
        print("\n" + "="*60)
        print("🌡️  THERMAL MODEL DEĞERLENDİRMESİ")
        print("="*60)
        evaluate_model(thermal_model, thermal_val, "evaluation_results/thermal")
        create_confusion_matrix(
            thermal_model,
            "Dataset_Total/Thermal_Dataset_split/val",
            save_path="evaluation_results/thermal/confusion_matrix.png"
        )
        
        # Model karşılaştırması
        print("\n" + "="*60)
        print("⚖️  MODEL KARŞILAŞTIRMASI")
        print("="*60)
        compare_models(rgb_model, thermal_model, rgb_val, thermal_val)
        
        print("\n" + "="*60)
        print("✅ TÜM DEĞERLENDİRMELER TAMAMLANDI!")
        print("="*60)
        print("📁 Sonuçlar 'evaluation_results' klasöründe kaydedildi.")
        
    except FileNotFoundError as e:
        print(f"\n❌ Dosya bulunamadı: {e}")
        print("💡 Önce modelleri eğittiğinizden emin olun:")
        print("   python train_yolov8_rgb.py")
        print("   python train_yolov8_thermal.py")
    except Exception as e:
        print(f"\n❌ Hata: {e}")
        raise
