import os
import shutil
import random
from glob import glob


def _is_image(filename: str) -> bool:
    return filename.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"))


def collect_images_by_health(src_root: str):
    """
    Verilen kök klasördeki (ör. RGB_Dataset) alt klasörlerin adlarına göre
    'stressed' vs 'unstressed' (healthy) olarak görselleri topla.

    Beklenen kaynak yapı örneği:
      RGB_Dataset/
        Guava Healthy/
        Guava Stressed/
        Mango stressed/
        Lemmon Healthy/

    Dönüş:
      {
        'stressed': [list of absolute image paths],
        'unstressed': [list of absolute image paths]
      }
    """
    buckets = {"stressed": [], "unstressed": []}

    if not os.path.isdir(src_root):
        raise FileNotFoundError(f"Kaynak klasör bulunamadı: {src_root}")

    for name in os.listdir(src_root):
        subdir = os.path.join(src_root, name)
        if not os.path.isdir(subdir):
            continue

        lname = name.lower()
        label = None
        if "stressed" in lname:
            label = "stressed"
        elif "healthy" in lname:
            label = "unstressed"
        else:
            # Health durumu içermeyen klasörleri atla
            print(f"Uyarı: Sağlık durumu tespit edilemedi, atlanıyor: {subdir}")
            continue

        # Alt klasördeki tüm resimleri topla (sadece 1 seviye)
        files = [f for f in os.listdir(subdir) if _is_image(f)]
        files = [os.path.join(subdir, f) for f in files]

        buckets[label].extend(files)

    return buckets


def make_yolov8_classification_split(src_root: str, dst_root: str, train_ratio: float = 0.8, seed: int = 42):
    """
    YOLOv8 sınıflandırma formatında train/val bölünmesi oluşturur.

    Çıktı yapı:
      dst_root/
        train/
          stressed/
          unstressed/
        val/
          stressed/
          unstressed/
    """
    random.seed(seed)

    buckets = collect_images_by_health(src_root)

    # Hedef klasörleri oluştur
    for split in ("train", "val"):
        for cls in ("stressed", "unstressed"):
            os.makedirs(os.path.join(dst_root, split, cls), exist_ok=True)

    summary = {}
    for cls, files in buckets.items():
        files = list(files)
        random.shuffle(files)
        n_total = len(files)
        n_train = int(n_total * train_ratio)
        train_files = files[:n_train]
        val_files = files[n_train:]

        # Kopyalama
        for src in train_files:
            dst = os.path.join(dst_root, "train", cls, os.path.basename(src))
            shutil.copy2(src, dst)
        for src in val_files:
            dst = os.path.join(dst_root, "val", cls, os.path.basename(src))
            shutil.copy2(src, dst)

        summary[cls] = {"train": len(train_files), "val": len(val_files), "total": n_total}

    # Özet yazdır
    print(f"\n✅ Bölme tamamlandı: {src_root} -> {dst_root}")
    for cls in ("stressed", "unstressed"):
        s = summary.get(cls, {"train": 0, "val": 0, "total": 0})
        print(f"  {cls}: train={s['train']}  val={s['val']}  total={s['total']}")


if __name__ == "__main__":
    # Giriş klasörleri (var olan yapı)
    rgb_src = os.path.join("Dataset_Total", "RGB_Dataset")
    thermal_src = os.path.join("Dataset_Total", "Thermal_Dataset")

    # Çıkış klasörleri (YOLOv8 sınıflandırma formatı için)
    rgb_dst = os.path.join("Dataset_Total", "RGB_Dataset_split")
    thermal_dst = os.path.join("Dataset_Total", "Thermal_Dataset_split")

    # Oluştur ve kopyala (80/20)
    make_yolov8_classification_split(rgb_src, rgb_dst, train_ratio=0.8, seed=42)
    make_yolov8_classification_split(thermal_src, thermal_dst, train_ratio=0.8, seed=42)
