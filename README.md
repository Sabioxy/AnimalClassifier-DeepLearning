# 🐱🐶 Sevimli Hayvan Dostum 🦋🐘

Bu proje, makine öğrenmesi kullanarak hayvan görsellerini sınıflandıran sevimli bir web uygulamasıdır.

## 🎯 Özellikler

- **10 Farklı Hayvan Sınıfı**: Kelebek, Kedi, Tavuk, İnek, Köpek, Fil, At, Koyun, Örümcek, Sincap
- **Yüksek Doğruluk**: ResNet50 modeli ile %98+ doğruluk oranı
- **Ponçik Tasarım**: Sevimli ve kullanıcı dostu arayüz
- **Anlık Tahmin**: Resim yüklediğinizde anında sonuç
- **Eğlenceli Bilgiler**: Her hayvan için sevimli bilgiler

## 🚀 Kurulum

### Gereksinimler
```bash
pip install -r requirements.txt
```

### Kullanım
```bash
cd animal_classifier_website
python app.py
```

Tarayıcınızda `http://localhost:5000` adresine gidin.

## 📁 Proje Yapısı

```
DeepLearning/
├── animal_classifier_website/     # Web uygulaması
│   ├── app.py                    # Flask sunucusu
│   ├── templates/
│   │   └── index.html           # Ana sayfa
│   └── requirements.txt         # Bağımlılıklar
├── animals_classification/       # Model eğitimi
│   ├── train.py                 # Eğitim scripti
│   └── data/                    # Eğitim verisi
├── models/                      # Eğitilmiş modeller
└── data/                        # Veri seti
```

## 🤖 Model Detayları

- **Mimari**: ResNet50 (Transfer Learning)
- **Dataset**: Animals-10 (Kaggle)
- **Doğruluk**: %98.86
- **Sınıflar**: 10 hayvan türü

## 🎨 Teknolojiler

- **Backend**: Flask, PyTorch
- **Frontend**: HTML5, CSS3, JavaScript
- **AI/ML**: ResNet50, Transfer Learning
- **Tasarım**: Responsive, Ponçik UI

## 🐾 Desteklenen Hayvanlar

1. 🦋 Kelebek
2. 🐱 Kedi  
3. 🐓 Tavuk
4. 🐄 İnek
5. 🐕 Köpek
6. 🐘 Fil
7. 🐎 At
8. 🐑 Koyun
9. 🕷️ Örümcek
10. 🐿️ Sincap

## 📸 Kullanım

1. Web sayfasını açın
2. "Resim Seç" butonuna tıklayın
3. Hayvan resmini yükleyin
4. "Tahmin Et" butonuna basın
5. Sonuçları görün! 🎉

## 🔧 Geliştirme

Model yeniden eğitmek için:
```bash
cd animals_classification
python train.py
```

## 📊 Performans

- Test Accuracy: %98.86
- Model Size: ~95MB
- Inference Time: <1 saniye

## 🤝 Katkıda Bulunma

1. Fork yapın
2. Feature branch oluşturun
3. Commit yapın
4. Push edin
5. Pull request açın

## 📄 Lisans

Bu proje MIT lisansı altında lisanslanmıştır.

## 🙏 Teşekkürler

- Animals-10 dataset için Kaggle
- Transfer learning için PyTorch
- Sevimli tasarım ilhamı

---

**🐾 Sevimli hayvan dostlarınızı keşfedin! 🐾**