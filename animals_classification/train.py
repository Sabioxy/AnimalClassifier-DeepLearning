"""
Animals-10 Classification Training
=================================
Basit PyTorch ile hayvan sınıflandırması
"""

import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms, models
import torch.optim as optim
from tqdm import tqdm
import time
import kagglehub
import glob
from PIL import Image
import numpy as np
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# CUDA kullanımı
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🎮 Device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# Basit ayarlar
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.001
IMG_SIZE = 224
NUM_CLASSES = 10

# Animals-10 sınıfları
CLASSES = [
    "dog",
    "horse",
    "elephant",
    "butterfly",
    "chicken",
    "cat",
    "cow",
    "sheep",
    "spider",
    "squirrel",
]

# İtalyanca-İngilizce çeviri sözlüğü
TRANSLATE = {
    "cane": "dog",
    "cavallo": "horse",
    "elefante": "elephant",
    "farfalla": "butterfly",
    "gallina": "chicken",
    "gatto": "cat",
    "mucca": "cow",
    "pecora": "sheep",
    "ragno": "spider",
    "scoiattolo": "squirrel",
}


def download_animals10_dataset():
    """Animals-10 veri setini Kaggle'dan indir"""
    print("🐾 Animals-10 veri seti Kaggle'dan indiriliyor...")

    # Kaggle'dan veri setini indir
    path = kagglehub.dataset_download("alessiocorrado99/animals10")
    print(f"📂 Veri seti yolu: {path}")

    # raw-img klasörü altında veriler var
    raw_img_path = os.path.join(path, "raw-img")
    if os.path.exists(raw_img_path):
        return raw_img_path
    else:
        return path


def prepare_dataset():
    """Veri setini train/val/test olarak böl"""
    import shutil
    from sklearn.model_selection import train_test_split
    import glob

    raw_path = download_animals10_dataset()

    # Klasörleri oluştur
    for split in ["train", "val", "test"]:
        for class_name in CLASSES:
            os.makedirs(f"data/{split}/{class_name}", exist_ok=True)

    print("📊 Veri seti bölünüyor...")

    for class_name in CLASSES:
        # İtalyanca klasör isimlerini kontrol et
        italian_names = [k for k, v in TRANSLATE.items() if v == class_name]

        class_path = None
        # Önce İngilizce isim dene
        test_path = os.path.join(raw_path, class_name)
        if os.path.exists(test_path):
            class_path = test_path
        else:
            # İtalyanca isimleri dene
            for italian_name in italian_names:
                test_path = os.path.join(raw_path, italian_name)
                if os.path.exists(test_path):
                    class_path = test_path
                    break

        if class_path and os.path.exists(class_path):
            # Farklı uzantıları kontrol et
            images = []
            for ext in ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]:
                images.extend(glob.glob(os.path.join(class_path, ext)))

            # Train/val/test böl (70/15/15)
            train_imgs, temp_imgs = train_test_split(
                images, test_size=0.3, random_state=42
            )
            val_imgs, test_imgs = train_test_split(
                temp_imgs, test_size=0.5, random_state=42
            )

            # Dosyaları kopyala
            for img_list, split in [
                (train_imgs, "train"),
                (val_imgs, "val"),
                (test_imgs, "test"),
            ]:
                for img_path in img_list:
                    dst_path = f"data/{split}/{class_name}/{os.path.basename(img_path)}"
                    shutil.copy2(img_path, dst_path)

            print(
                f"✅ {class_name}: {len(train_imgs)} train, {len(val_imgs)} val, {len(test_imgs)} test"
            )
        else:
            print(f"❌ {class_name} klasörü bulunamadı!")

    print("🎉 Veri seti hazırlandı!")


def get_transforms():
    """Basit data transforms"""
    train_transform = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    val_transform = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    return train_transform, val_transform


def create_model():
    """ResNet50 modeli oluştur"""
    model = models.resnet50(weights="DEFAULT")  # Yeni API - pretrained yerine weights
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    return model


def create_data_loaders():
    """Data loader'ları oluştur"""
    from torchvision.datasets import ImageFolder

    train_transform, val_transform = get_transforms()

    train_dataset = ImageFolder("data/train", transform=train_transform)
    val_dataset = ImageFolder("data/val", transform=val_transform)

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )

    return train_loader, val_loader


def train_model():
    """Ana eğitim fonksiyonu - Gelişmiş metrikleri kaydet"""
    print("\n🚀 Animals-10 eğitimi başlatılıyor...")
    print("=" * 50)

    # Model ve data
    model = create_model().to(device)
    train_loader, val_loader = create_data_loaders()

    # Loss ve optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

    # Metrikleri kaydetmek için listeler
    train_losses = []
    train_accuracies = []
    val_losses = []
    val_accuracies = []

    # En iyi accuracy
    best_val_acc = 0.0
    start_time = time.time()

    for epoch in range(EPOCHS):
        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        # Training progress bar with live metrics
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} - Train")

        for batch_idx, (inputs, targets) in enumerate(train_pbar):
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            train_total += targets.size(0)
            train_correct += (predicted == targets).sum().item()

            # Her 10 batch'te bir metrikleri güncelle
            if batch_idx % 10 == 0:
                current_acc = (
                    100.0 * train_correct / train_total if train_total > 0 else 0
                )
                current_loss = train_loss / (batch_idx + 1)
                train_pbar.set_postfix(
                    {"Loss": f"{current_loss:.4f}", "Acc": f"{current_acc:.2f}%"}
                )

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        # Validation progress bar with live metrics
        val_pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{EPOCHS} - Val")

        with torch.no_grad():
            for batch_idx, (inputs, targets) in enumerate(val_pbar):
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)

                val_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                val_total += targets.size(0)
                val_correct += (predicted == targets).sum().item()

                # Her batch'te metrikleri güncelle
                current_acc = 100.0 * val_correct / val_total if val_total > 0 else 0
                current_loss = val_loss / (batch_idx + 1)
                val_pbar.set_postfix(
                    {"Loss": f"{current_loss:.4f}", "Acc": f"{current_acc:.2f}%"}
                )

        # Sonuçları hesapla
        train_acc = 100.0 * train_correct / train_total
        val_acc = 100.0 * val_correct / val_total
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)

        # Metrikleri kaydet
        train_losses.append(avg_train_loss)
        train_accuracies.append(train_acc)
        val_losses.append(avg_val_loss)
        val_accuracies.append(val_acc)

        print(
            f"Epoch {epoch+1:2d}: Train Acc: {train_acc:6.2f}% | Val Acc: {val_acc:6.2f}% | "
            f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}"
        )

        scheduler.step()
        # Removed redundant and incorrectly indented scheduler.step()

        # En iyi modeli kaydet
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            os.makedirs("models", exist_ok=True)

            # Timestamp ile model adı
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            model_path = f"models/animals10_resnet50_{timestamp}_acc{val_acc:.2f}.pth"

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_acc": val_acc,
                    "val_loss": avg_val_loss,
                    "train_acc": train_acc,
                    "train_loss": avg_train_loss,
                    "class_names": CLASSES,
                    "model_name": "ResNet50",
                    "timestamp": timestamp,
                },
                model_path,
            )
            print(
                f"💾 Yeni en iyi model kaydedildi! Val Acc: {val_acc:.2f}% -> {model_path}"
            )

    training_time = time.time() - start_time
    print(f"\n🏁 Eğitim {training_time/60:.1f} dakikada tamamlandı")
    print(f"🏆 En iyi validation accuracy: {best_val_acc:.2f}%")

    # Training grafiklerini çiz
    plot_training_history(train_losses, train_accuracies, val_losses, val_accuracies)

    return best_val_acc, model_path


def plot_training_history(train_losses, train_accuracies, val_losses, val_accuracies):
    """Training geçmişini grafik olarak çiz"""
    os.makedirs("plots", exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # Loss grafiği
    epochs = range(1, len(train_losses) + 1)
    ax1.plot(epochs, train_losses, "b-", label="Training Loss")
    ax1.plot(epochs, val_losses, "r-", label="Validation Loss")
    ax1.set_title("Model Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True)

    # Accuracy grafiği
    ax2.plot(epochs, train_accuracies, "b-", label="Training Accuracy")
    ax2.plot(epochs, val_accuracies, "r-", label="Validation Accuracy")
    ax2.set_title("Model Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    plt.savefig(f"plots/training_history_{timestamp}.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"📊 Training grafikleri kaydedildi: plots/training_history_{timestamp}.png")


def test_model(model_path=None):
    """Test setinde kapsamlı değerlendirme - Precision, Recall, F1-Score"""
    print("\n🔬 Test setinde kapsamlı değerlendirme...")

    from torchvision.datasets import ImageFolder

    # Model yükle
    model = create_model().to(device)

    if model_path is None:
        # En son kaydedilen modeli bul
        model_files = glob.glob("models/*.pth")
        if model_files:
            model_path = max(model_files, key=os.path.getctime)
            print(f"📂 Model yükleniyor: {model_path}")
        else:
            print("❌ Model dosyası bulunamadı!")
            return

    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Test data
    _, val_transform = get_transforms()
    test_dataset = ImageFolder("data/test", transform=val_transform)
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )

    # Tahminleri ve gerçek değerleri topla
    all_predictions = []
    all_targets = []
    all_probabilities = []

    print("🔄 Test seti değerlendiriliyor...")
    with torch.no_grad():
        for inputs, targets in tqdm(test_loader, desc="Test"):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            probabilities = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)

            all_predictions.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())

    # Genel accuracy
    test_acc = (
        100.0
        * sum(np.array(all_predictions) == np.array(all_targets))
        / len(all_targets)
    )
    print(f"\n🏁 Genel Test Accuracy: {test_acc:.2f}%")

    # Precision, Recall, F1-Score hesapla
    precision, recall, f1, support = precision_recall_fscore_support(
        all_targets, all_predictions, average=None, labels=range(NUM_CLASSES)
    )

    # Ortalama metrikler
    macro_precision = np.mean(precision)
    macro_recall = np.mean(recall)
    macro_f1 = np.mean(f1)

    weighted_precision = np.average(precision, weights=support)
    weighted_recall = np.average(recall, weights=support)
    weighted_f1 = np.average(f1, weights=support)

    print(f"\n📊 GENEL METRİKLER:")
    print(f'{"Metric":<20} {"Macro Avg":<12} {"Weighted Avg":<12}')
    print("-" * 45)
    print(f'{"Precision":<20} {macro_precision:<12.4f} {weighted_precision:<12.4f}')
    print(f'{"Recall":<20} {macro_recall:<12.4f} {weighted_recall:<12.4f}')
    print(f'{"F1-Score":<20} {macro_f1:<12.4f} {weighted_f1:<12.4f}')

    print(f"\n📋 SINIF BAZINDA DETAYLAR:")
    print(
        f'{"Class":<12} {"Precision":<10} {"Recall":<10} {"F1-Score":<10} {"Support":<8}'
    )
    print("-" * 60)

    for i, class_name in enumerate(CLASSES):
        print(
            f"{class_name:<12} {precision[i]:<10.4f} {recall[i]:<10.4f} {f1[i]:<10.4f} {support[i]:<8}"
        )

    # Confusion Matrix çiz
    plot_confusion_matrix(all_targets, all_predictions)

    # Classification report kaydet
    save_detailed_report(all_targets, all_predictions, test_acc, model_path)

    return test_acc, macro_f1


def plot_confusion_matrix(y_true, y_pred):
    """Confusion matrix çiz"""
    os.makedirs("plots", exist_ok=True)

    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES
    )
    plt.title("Confusion Matrix")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    plt.savefig(f"plots/confusion_matrix_{timestamp}.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"📊 Confusion matrix kaydedildi: plots/confusion_matrix_{timestamp}.png")


def save_detailed_report(y_true, y_pred, test_acc, model_path):
    """Detaylı raporu dosyaya kaydet"""
    os.makedirs("reports", exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = f"reports/classification_report_{timestamp}.txt"

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write("ANIMALS-10 CLASSIFICATION REPORT\n")
        f.write("=" * 80 + "\n")
        f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Model Path: {model_path}\n")
        f.write(f"Test Accuracy: {test_acc:.2f}%\n")
        f.write("\n")

        # Classification report
        report = classification_report(y_true, y_pred, target_names=CLASSES, digits=4)
        f.write("DETAILED CLASSIFICATION REPORT:\n")
        f.write("-" * 50 + "\n")
        f.write(report)
        f.write("\n")

        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        f.write("CONFUSION MATRIX:\n")
        f.write("-" * 50 + "\n")
        f.write("      " + "".join(f"{cls[:8]:>8}" for cls in CLASSES) + "\n")
        for i, row in enumerate(cm):
            f.write(f"{CLASSES[i][:8]:>6}" + "".join(f"{val:>8}" for val in row) + "\n")

    print(f"📄 Detaylı rapor kaydedildi: {report_path}")


if __name__ == "__main__":
    # Veri setini hazırla
    if not os.path.exists("data"):
        prepare_dataset()
    else:
        print("✅ Veri seti zaten hazır!")

    # Eğitim yap
    best_val_acc, model_path = train_model()

    # Test et
    test_acc, macro_f1 = test_model(model_path)

    # Final sonuçları özetle
    print(f"\n🎉 EĞİTİM TAMAMLANDI!")
    print("=" * 50)
    print(f"🏆 En iyi Validation Accuracy: {best_val_acc:.2f}%")
    print(f"🎯 Test Accuracy: {test_acc:.2f}%")
    print(f"📊 Macro F1-Score: {macro_f1:.4f}")
    print(f"💾 Model kaydedildi: {model_path}")
    print("📁 Grafikler: plots/ klasöründe")
    print("📄 Raporlar: reports/ klasöründe")
