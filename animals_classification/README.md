# Animals-10 Classification Project

Bu proje Animals-10 veri seti ile hayvan sınıflandırması yapmaktadır.

## Özellikler
- 10 farklı hayvan sınıfı
- PyTorch ResNet50 modeli
- CUDA desteği
- Otomatik veri indirme ve hazırlama

## Sınıflar
1. Dog (Köpek)
2. Horse (At)
3. Elephant (Fil)
4. Butterfly (Kelebek)
5. Chicken (Tavuk)
6. Cat (Kedi)
7. Cow (İnek)
8. Sheep (Koyun)
9. Spider (Örümcek)
10. Squirrel (Sincap)

## Kullanım
```bash
python train.py
```

Kod otomatik olarak:
1. Animals-10 veri setini indirir
2. Train/Val/Test olarak böler
3. ResNet50 ile eğitim yapar
4. Test sonuçlarını gösterir