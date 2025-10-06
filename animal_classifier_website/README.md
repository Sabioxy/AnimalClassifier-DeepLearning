# 🐾 Hayvan Tanıyıcı AI Website

%98.86 doğrulukla hayvan sınıflandırması yapan modern web sitesi!

## 🎯 Özellikler

- **Modern ve Responsive Tasarım** 📱
- **Drag & Drop Dosya Yükleme** 🖱️
- **Gerçek Zamanlı AI Tahminleri** 🤖
- **Animasyonlu Arayüz** ✨
- **Türkçe Dil Desteği** 🇹🇷
- **Hayvan Bilgileri ve İlginç Gerçekler** 📚

## 🚀 Kullanım

### Hızlı Başlatma
```bash
# Batch dosyasını çift tıklayın
start_website.bat
```

### Manuel Başlatma
```bash
# Gerekli paketleri yükleyin
pip install -r requirements.txt

# Website'i başlatın
python app.py
```

## 🌐 Erişim
Website otomatik olarak şu adreste çalışacak:
- **Yerel:** http://localhost:5000
- **Ağ:** http://[IP-ADRESINIZ]:5000

## 🐾 Desteklenen Hayvanlar

1. 🐕 **Köpek** - İnsanın en sadık dostu
2. 🐱 **Kedi** - Bağımsız ve zarif
3. 🐎 **At** - Güçlü ve asil
4. 🐘 **Fil** - En büyük kara memelisi
5. 🦋 **Kelebek** - Doğanın renkli süsü
6. 🐓 **Tavuk** - Çiftliğin vazgeçilmezi
7. 🐄 **İnek** - Beslenme kaynağımız
8. 🐑 **Koyun** - Yumuşak yünlü dostlar
9. 🕷️ **Örümcek** - Minik ağ örenler
10. 🐿️ **Sincap** - Çevik ağaç sakinleri

## 🎨 Teknolojiler

- **Backend:** Flask (Python)
- **AI Model:** PyTorch ResNet50
- **Frontend:** HTML5, CSS3, JavaScript
- **Tasarım:** Modern CSS Grid + Flexbox
- **Animasyonlar:** CSS3 Animations

## 📊 Model Performansı

- **Validation Accuracy:** %98.75
- **Test Accuracy:** %98.86
- **Macro F1-Score:** 0.9873

## 🔧 Özelleştirme

### Yeni Hayvan Ekleme
1. `CLASSES` listesine ekleyin
2. `TURKISH_NAMES` sözlüğüne çeviri ekleyin
3. `ANIMAL_INFO` sözlüğüne bilgi ekleyin
4. Modeli yeniden eğitin

### Tasarım Değişiklikleri
- `templates/index.html` dosyasındaki CSS'i düzenleyin
- Renk teması için gradient değerlerini değiştirin

## 🚨 Sorun Giderme

### Model Bulunamadı Hatası
```bash
# Animals classification klasöründe model var mı kontrol edin
ls ../animals_classification/models/
```

### Port Zaten Kullanımda
```bash
# Farklı port kullanın
python app.py --port 5001
```

## 🎉 İyi Eğlenceler!

Hayvan fotoğraflarınızı yükleyin ve AI'nın ne kadar doğru tahmin ettiğini görün! 🐾