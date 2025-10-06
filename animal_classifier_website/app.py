# -*- coding: utf-8 -*-
from flask import Flask, render_template, request, jsonify
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import io
import base64
import json
import os
import glob

app = Flask(__name__)
app.config["JSON_AS_ASCII"] = False  # UTF-8 emoji desteği için

# Model ayarları
NUM_CLASSES = 10
# ALFABETİK SIRA (PyTorch ImageFolder'ın kullandığı sıra)
CLASSES = [
    "butterfly",
    "cat",
    "chicken",
    "cow",
    "dog",
    "elephant",
    "horse",
    "sheep",
    "spider",
    "squirrel",
]

# Hayvan isimleri Türkçe çevirisi
TURKISH_NAMES = {
    "dog": "KÖPEK 🐕",
    "horse": "AT 🐎",
    "elephant": "FİL 🐘",
    "butterfly": "KELEBEK 🦋",
    "chicken": "TAVUK 🐓",
    "cat": "KEDİ 🐱",
    "cow": "İNEK 🐄",
    "sheep": "KOYUN 🐑",
    "spider": "ÖRÜMCEK 🕷️",
    "squirrel": "SİNCAP 🐿️",
}

# Hayvan hakkında geniş bilgi koleksiyonu
import random

ANIMAL_INFO = {
    "dog": {
        "name": "Köpek",
        "emoji": "🐕",
        "descriptions": [
            "İnsanın en sadık dostu! Oyuncu, sevimli ve çok zeki hayvanlar.",
            "Binlerce yıldır insanlarla yaşayan, sadık ve sevgi dolu canlılar.",
            "Farklı ırklarda, renklerde ve boyutlarda bulunan evcil hayvanlar.",
            "Güvenlik, arama-kurtarma ve rehberlik gibi birçok alanda çalışan zeki canlılar.",
            "Sosyal yaşam seven, sürü halinde yaşamayı tercih eden hayvanlar.",
            "Koklama duyuları insanlardan 40 kat daha güçlü olan şaşırtıcı canlılar.",
            "Çok hızlı öğrenen ve eğitilebilen, akıllı dört ayaklı dostlarımız.",
            "Farklı sesler çıkararak iletişim kuran, ekspresif hayvanlar.",
            "Egzersiz ve oyun oynamayı seven, aktif yaşam tarzına sahip canlılar.",
            "İnsan duygularını anlayabilen, empati sahibi eşsiz dostlarımız.",
        ],
        "fun_facts": [
            "Köpeklerin burun izi parmak izi gibi benzersizdir!",
            "Köpekler 10.000-100.000 farklı koku ayırt edebilirler!",
            "Ortalama bir köpek 3 yaşındaki çocuk kadar zekidir!",
            "Köpekler renkli göremezler, sadece mavi ve sarı tonlarını seçebilirler!",
            "Köpeklerin kalbi dakikada 70-120 kez atar!",
            "Köpekler rüya görürler ve rüyalarında havlarlar!",
            "Basenji ırkı köpekler havlayamaz, sadece yodel benzeri ses çıkarırlar!",
            "Köpekler insanlarla göz teması kurarak oksitosin hormonu salgılarlar!",
            "Dalmaçyalı köpekler tamamen beyaz doğarlar, benekleri sonradan çıkar!",
            "Köpeklerin ter bezleri sadece pençelerinde bulunur!",
        ],
    },
    "cat": {
        "name": "Kedi",
        "emoji": "🐱",
        "descriptions": [
            "Bağımsız, zarif ve sevimli ev hayvanları.",
            "Gece görme yetisi gelişmiş, sessizce hareket eden avcılar.",
            "Temizlik tutkunu, kendini sürekli yalayan titiz canlılar.",
            "Esnek vücutları sayesinde dar yerlerden geçebilen çevik hayvanlar.",
            "Mırıldayarak mutluluklarını ifade eden sevimli dostlarımız.",
            "Yüksek yerlerden atlayıp her zaman ayakları üzerine düşen akrobat canlılar.",
            "Fare ve böcek avlama özel olarak evrimleşmiş yetenekli avcılar.",
            "Territorial davranışlar gösteren, kendi alanlarını koruyan hayvanlar.",
            "Çok gelişmiş denge organına sahip, ince yerlerde yürüyebilen canlılar.",
            "İnsan sesini tanıyan ve farklı miyavlamalarla yanıt veren zeki hayvanlar.",
        ],
        "fun_facts": [
            "Kediler günde 12-16 saat uyurlar!",
            "Kediler 32 kas kullanarak kulaklarını hareket ettirirler!",
            "Kedilerin bıyıkları vücut genişlikleri kadar uzundur!",
            "Kediler ultrasonic ses duyabilirler, 64.000 Hz'e kadar!",
            "Kediler 9 yaşama sahip değil, sadece çok çevik ve şanslıdırlar!",
            "Kediler insanlarla konuşmak için özel miyavlama sesleri geliştirmişlerdir!",
            "Kedilerin gece görme yetisi insanlardan 6 kat daha iyidir!",
            "Kediler geri yürüyemezler, sadece ileri hareket edebilirler!",
            "Kedilerin kalp atışı dakikada 110-140 arasındadır!",
            "Kediler 30'dan fazla farklı ses çıkarabilirler!",
        ],
    },
    "horse": {
        "name": "At",
        "emoji": "🐎",
        "descriptions": [
            "Güçlü, hızlı ve asil hayvanlar.",
            "Tarih boyunca ulaşım ve tarımda insana yardım eden noble canlılar.",
            "Güçlü bacakları ve kasları ile uzun mesafe koşabilen dayanıklı hayvanlar.",
            "Sosyal yaşam seven, sürü halinde yaşayan akıllı canlılar.",
            "Çok gelişmiş hafızaya sahip, yolları ve yerleri hatırlayan hayvanlar.",
            "İnsan duygularını anlayabilen, empatik ve hassas canlılar.",
            "Farklı gaitleri (yürüyüş şekilleri) ile hareket edebilen atletik hayvanlar.",
            "Güçlü çene kasları ile sert otları çiğneyebilen otçul canlılar.",
            "Kulakları, kuyruğu ve vücut duruşu ile iletişim kuran ekspresif hayvanlar.",
            "Spor, eğlence ve tedavi amaçlı kullanılan çok yönlü dostlarımız.",
        ],
        "fun_facts": [
            "Atlar 360 derece görebilirler!",
            "Atlar 25 mil/saat hızla koşabilirler!",
            "Atların dişleri hayat boyu büyümeye devam eder!",
            "Atlar ayakta uyuyabilirler!",
            "Atların kalbi 8-10 pound ağırlığındadır!",
            "Atlar 25-30 yıl yaşayabilirler!",
            "Atlar renkli görebilirler ama insanlar kadar net değil!",
            "Atların beyni 1.5 pound ağırlığındadır!",
            "Atlar 65 km/saat hıza ulaşabilirler!",
            "Atlar birbirlerini seslerinden tanırlar!",
        ],
    },
    "elephant": {
        "name": "Fil",
        "emoji": "🐘",
        "descriptions": [
            "Karada yaşayan en büyük memeli hayvan.",
            "Uzun hortumları ile her şeyi kavrayabilen akıllı devler.",
            "Güçlü hafızaları ve uzun yaşam süreleri ile bilinen bilge canlılar.",
            "Sosyal yapıları gelişmiş, aile bağları güçlü olan toplumsal hayvanlar.",
            "Kalın derileri sayesinde sıcak iklimlerde yaşayabilen dayanıklı canlılar.",
            "Otçul beslenme düzeni olan, günde 300 kg bitki tüketen büyük hayvanlar.",
            "Su sevgisi olan, çamurda yuvarlanmayı seven temizlik meraklısı canlılar.",
            "Yavruları için son derece koruyucu olan, fedakar anne babalar.",
            "Ultrasonik seslerle uzun mesafelerde iletişim kurabilen zeki hayvanlar.",
            "Nesli tehlikede olan, korunması gereken değerli canlılarımız.",
        ],
        "fun_facts": [
            "Filler mükemmel hafızaya sahiptirler!",
            "Filler günde 300 litre su içebilirler!",
            "Filler 22 aylık hamilelik süreci geçirirler!",
            "Filler hortumlarında 40.000 kas bulunur!",
            "Filler 70 yıla kadar yaşayabilirler!",
            "Filler infrasonik sesler çıkararak kilometrelerce uzaktan haberleşirler!",
            "Filler ölümü ve kayıpları yas tutarak geçirirler!",
            "Filler 6 ton ağırlığa kadar çıkabilirler!",
            "Filler günde 18 saat beslenirler!",
            "Filler yüzme bilirler ve suya meraklıdırlar!",
        ],
    },
    "butterfly": {
        "name": "Kelebek",
        "emoji": "🦋",
        "descriptions": [
            "Renkli kanatları ile doğanın süsü.",
            "Metamorfoza uğrayan, tırtıldan kelebeğe dönüşen mucizevi canlılar.",
            "Çiçek nektarıyla beslenen, tozlaşmaya yardım eden faydalı böcekler.",
            "Çok kısa yaşam süresine sahip ama çok güzel olan nazik canlılar.",
            "Kanatlarındaki desenler ve renklerle tanınan sanat eseri hayvanlar.",
            "Soğuk havalarda göç eden, uzun yolculuklar yapabilen dayanıklı böcekler.",
            "Çok hassas antenlere sahip, kokuları uzaktan algılayabilen canlılar.",
            "Yumurtadan çıkıp 4 evre geçiren (tam metamorfoz) ilginç böcekler.",
            "Çiçek bahçelerinin vazgeçilmez süsü, renk renk uçan güzellikler.",
            "Çok hafif ve narin yapıları olan, rüzgarda dans eden zarif canlılar.",
        ],
        "fun_facts": [
            "Kelebekler ayaklarıyla tat alırlar!",
            "Kelebekler ultraviyole ışık görebilirler!",
            "Kelebekler sadece sıvı besin alabilirler!",
            "Monarh kelebekler 3000 mil göç edebilirler!",
            "Kelebekler kanatlarındaki pullar sayesinde renklidir!",
            "Kelebekler soğuk kanlı oldukları için güneşte ısınmaları gerekir!",
            "Kelebekler 2 hafta ile 8 ay arası yaşayabilirler!",
            "Kelebekler çiçeklerin şeklini değiştirmişlerdir (ko-evolüsyon)!",
            "Kelebekler 360 derece görebilirler!",
            "Kelebekler antenlerini koklama organı olarak kullanırlar!",
        ],
    },
    "chicken": {
        "name": "Tavuk",
        "emoji": "🐓",
        "descriptions": [
            "Çiftliklerin vazgeçilmez sakinleri.",
            "Yumurta ve etiyle insanlara fayda sağlayan ekonomik hayvanlar.",
            "Sosyal yaşam seven, birlikte yaşamayı tercih eden sürü hayvanları.",
            "Toprağı eşeleyen, böcek ve tohum arayan aktif canlılar.",
            "Erkekleri (horozlar) sabah ötüşleriyle ünlü olan sesli hayvanlar.",
            "Ana güdüsü güçlü, yavrularını korumak için her şeyi yapan fedakar anneler.",
            "Uçabilme yetenekleri sınırlı olan, daha çok yerde yaşayan kuşlar.",
            "Farklı ırklarda ve renklerde bulunan, çeşitlilik gösteren evcil kuşlar.",
            "Çok çabuk üreyebilen, hızla çoğalabilen verimli hayvanlar.",
            "İnsanlarla binlerce yıldır birlikte yaşayan, uyum sağlamış canlılar.",
        ],
        "fun_facts": [
            "Tavuklar 300'den fazla ses çıkarabilirler!",
            "Tavuklar renkli rüyalar görürler!",
            "Tavuklar 4 saniye hafızaya sahiptirler!",
            "Tavuklar günde 1 yumurta bırakabilirler!",
            "Tavuklar 24 farklı çağrışım sesine sahiptirler!",
            "Tavuklar matematik yapabilirler (basit hesaplamalar)!",
            "Tavuklar kendilerini aynada tanıyabilirler!",
            "Tavuklar UV ışık görebilirler!",
            "Tavuklar 6-8 yıl yaşayabilirler!",
            "Tavuklar sosyal hiyerarşi kurarlar (gagalama sırası)!",
        ],
    },
    "cow": {
        "name": "İnek",
        "emoji": "🐄",
        "descriptions": [
            "Sütü ve eti ile beslenme kaynaklarımızdan biri.",
            "Büyük, uysal ve sakin karakterli çiftlik hayvanları.",
            "Otçul beslenme düzenine sahip, çimleri yiyerek büyüyen canlılar.",
            "Sosyal yaşam seven, sürü halinde yaşamayı tercih eden hayvanlar.",
            "Çok gelişmiş mide sistemine sahip (4 bölmeli) geviş getiren canlılar.",
            "Anne sütü üreterek yavrularını besleyen, besleyici süt veren hayvanlar.",
            "Ağır ama uysal, insanlara zarar vermeyen barışçıl canlılar.",
            "Geniş meralarda otlayarak doğal çevre düzenleyicisi olan faydalı hayvanlar.",
            "Farklı ırklarda, boyutlarda ve renklerden oluşan çeşitli evcil hayvanlar.",
            "Ekonomik değeri yüksek, tarım sektörünün vazgeçilmez unsurları.",
        ],
        "fun_facts": [
            "İnekler en iyi arkadaşları vardır!",
            "İnekler günde 40 litre süt verebilirler!",
            "İnekler 4 mideye sahiptirler!",
            "İnekler günde 8 saat çiğner geviş getirirler!",
            "İnekler merdiven çıkabilir ama inemezler!",
            "İnekler 50 farklı kişiyi tanıyabilirler!",
            "İnekler müzik dinlemeyi severler, süt verimi artar!",
            "İnekler kuzey-güney yönünde uyumayı tercih ederler!",
            "İnekler 25 yıla kadar yaşayabilirler!",
            "İnekler 360 derece görüş açısına sahiptirler!",
        ],
    },
    "sheep": {
        "name": "Koyun",
        "emoji": "🐑",
        "descriptions": [
            "Yumuşak yünleriyle bilinen çiftlik hayvanları.",
            "Sürü halinde yaşayan, sosyal yapıları gelişmiş uysal canlılar.",
            "Yünleri tekstil sanayinde kullanılan ekonomik değeri yüksek hayvanlar.",
            "Otçul beslenme düzenine sahip, çimleri otlayarak yaşayan sakin canlılar.",
            "Çoban köpekleri ile birlikte yaşayan, yönlendirilmeye uygun hayvanlar.",
            "Farklı ırklarda ve yün kalitelerinde bulunan çeşitlilik gösteren canlılar.",
            "Anne sütü ve eti ile de fayda sağlayan çok amaçlı çiftlik hayvanları.",
            "Uysal ve sakin karakterli, insanlara kolayca alışabilen dostane canlılar.",
            "Meralarda otlayarak doğal çevre temizliği yapan faydalı hayvanlar.",
            "Geleneksel çiftçilik kültürünün vazgeçilmez parçası olan tarihi canlılar.",
        ],
        "fun_facts": [
            "Koyunlar 50 farklı yüzü hatırlayabilirler!",
            "Koyunlar renkleri ayırt edebilirler!",
            "Koyunlar 10-12 yıl yaşayabilirler!",
            "Koyunlar çok iyi yüzücülerdir!",
            "Koyunlar yılda 2 kez kırpılabilirler!",
            "Koyunlar çok güçlü sürü güdüsüne sahiptirler!",
            "Koyunlar insanları seslerinden tanırlar!",
            "Koyunlar stresi azaltıcı etkiye sahiptirler (pet terapi)!",
            "Koyunlar 20'den fazla ses çıkarabilirler!",
            "Koyunlar 300 derece görüş açısına sahiptirler!",
        ],
    },
    "spider": {
        "name": "Örümcek",
        "emoji": "🕷️",
        "descriptions": [
            "Ağ örebilen minik avcılar.",
            "8 bacaklı, suya dayanıklı ipek ağlar kurabilen ustalar.",
            "Böcek kontrolünde doğal düzenleyici olan faydalı canlılar.",
            "Zehirli çeneleri ile avlarını etkisiz hale getiren etkili avcılar.",
            "Çok farklı türlerde ve boyutlarda bulunan çeşitlilik kralları.",
            "Ev içlerinde yaşayarak zararlı böcekleri yiyen faydalı temizlik görevlileri.",
            "Mükemmel mühendislik harikası ağlar kurabilen doğal mimarlar.",
            "Titreşimi algılayarak avlarını yakalayan hassas algılı canlılar.",
            "Çoğu türü insanlara zararsız olan, korkusuz yaklaşılabilecek küçük dostlar.",
            "Ekolojik dengenin vazgeçilmez parçası olan doğal pest kontrol uzmanları.",
        ],
        "fun_facts": [
            "Örümcek ağı çelikten 5 kat daha güçlüdür!",
            "Örümcekler 8 gözle dünyayı görürler!",
            "Örümcekler kendi ağlarına takılmazlar!",
            "Örümcekler yılda 2000 böcek yerler!",
            "Örümcekler bacaklarını kaybedince yenilerini üretebilirler!",
            "Örümcekler titreşimi 1 saniyenin milyarda birinde algılarlar!",
            "Örümcek ipeği su geçirmez ve elastiktir!",
            "Örümcekler dünyada 45.000 farklı türe sahiptirler!",
            "Örümcekler avcı oldukları halde çiçek nektarı da içerler!",
            "Örümcekler uzayda da ağ örebilirler!",
        ],
    },
    "squirrel": {
        "name": "Sincap",
        "emoji": "🐿️",
        "descriptions": [
            "Çevik ve hızlı ağaç sakinleri.",
            "Fındık ve tohum biriktirme konusunda uzman küçük canlılar.",
            "Kuyrukları ile denge kurabilen akrobat hayvanlar.",
            "Ağaçtan ağaca sıçrayabilen atletik orman sakinleri.",
            "Kış uykusu çekmeyen, aktif kalan dayanıklı küçük memeliler.",
            "Çok hızlı hareket edebilen, zor yakalanabilen çeviklik şampiyonları.",
            "Doğal orman ekosisteminin önemli parçası olan tohum dağıtıcıları.",
            "Meraklı ve zeki, problem çözme yetenekleri gelişmiş canlılar.",
            "Şehir parklarına uyum sağlamış, insanlarla barış içinde yaşayan hayvanlar.",
            "Sevimli görünümleri ile doğa severlerin favori gözlem nesneleri.",
        ],
        "fun_facts": [
            "Sincaplar fındık saklamayı unutabilirler!",
            "Sincaplar saatte 32 km hız yapabilirler!",
            "Sincaplar 20 feet yükseklikten düşebilirler!",
            "Sincaplar renkleri görebilirler!",
            "Sincaplar kuyruklarını şemsiye gibi kullanırlar!",
            "Sincaplar 4 ön dişleri hayat boyu büyür!",
            "Sincaplar her yıl binlerce ağaç dikerler (unutulan fındıklar)!",
            "Sincaplar 15-20 yıl yaşayabilirler!",
            "Sincaplar birbirlerine isimle seslenirler!",
            "Sincaplar matematiksel olarak spiral şeklinde hareket ederler!",
        ],
    },
}

# Global model değişkeni
model = None


def load_model():
    """En son kaydedilen modeli yükle"""
    global model

    # Model klasörü yolları - birden fazla yol dene
    possible_paths = [
        "../animals_classification/models/*.pth",  # Bir üst klasör
        "../../animals_classification/models/*.pth",  # İki üst klasör
        "./models/*.pth",  # Aynı klasör
        "../models/*.pth",  # Bir üst klasörde models
        "animals_classification/models/*.pth",  # Alt klasör
    ]

    model_files = []
    for path_pattern in possible_paths:
        files = glob.glob(path_pattern)
        if files:
            model_files = files
            print(f"✅ Model dosyaları bulundu: {path_pattern}")
            break

    if not model_files:
        # Mevcut dizinleri listele
        current_dir = os.getcwd()
        parent_dir = os.path.dirname(current_dir)
        print(f"❌ Model bulunamadı!")
        print(f"📂 Şu an: {current_dir}")
        print(f"📂 Üst klasör: {parent_dir}")
        print(f"📋 Mevcut dosyalar:")
        for item in os.listdir(current_dir):
            print(f"   {item}")
        if os.path.exists(parent_dir):
            print(f"📋 Üst klasördeki dosyalar:")
            for item in os.listdir(parent_dir):
                print(f"   {item}")
        raise FileNotFoundError("Model dosyası bulunamadı!")

    latest_model = max(model_files, key=os.path.getctime)
    print(f"Model yükleniyor: {latest_model}")

    # Model oluştur
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)

    # Checkpoint yükle
    checkpoint = torch.load(latest_model, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("✅ Model başarıyla yüklendi!")
    return latest_model


def get_image_transforms():
    """Görüntü dönüşümleri"""
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


def predict_image(image):
    """Görüntüyü sınıflandır"""
    if model is None:
        load_model()

    # Görüntüyü dönüştür
    transform = get_image_transforms()
    image_tensor = transform(image).unsqueeze(0)

    # Tahmin yap
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        top_prob, top_class = torch.topk(probabilities, 5)

    # Sonuçları hazırla
    results = []
    for i in range(5):
        class_idx = top_class[0][i].item()
        prob = top_prob[0][i].item()
        class_name = CLASSES[class_idx]
        animal_info = ANIMAL_INFO[class_name]

        # Rastgele açıklama ve ilginç bilgi seç
        random_description = random.choice(animal_info["descriptions"])
        random_fun_fact = random.choice(animal_info["fun_facts"])

        results.append(
            {
                "class": class_name,
                "name": TURKISH_NAMES[class_name],
                "probability": prob,
                "percentage": prob * 100,
                "info": {
                    "description": random_description,
                    "fun_fact": random_fun_fact,
                },
            }
        )

    return results


@app.route("/")
def index():
    """Ana sayfa"""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """Görüntü tahmin API'si"""
    try:
        # Görüntüyü al
        file = request.files.get("file")  # Frontend'den gelen field name "file"
        if not file:
            return jsonify({"success": False, "error": "Görüntü bulunamadı"}), 400

        # Görüntüyü işle
        image = Image.open(file.stream)
        if image.mode != "RGB":
            image = image.convert("RGB")

        # Tahmin yap
        results = predict_image(image)

        # Frontend'e uygun format
        if results:
            main_prediction = results[0]
            return jsonify(
                {
                    "success": True,
                    "prediction": main_prediction["name"],  # Türkçe adı gönder
                    "confidence": f"{main_prediction['percentage']:.2f}",
                    "description": main_prediction["info"]["description"],
                    "fun_fact": main_prediction["info"]["fun_fact"],
                    "all_predictions": [
                        {
                            "class": r["name"],
                            "confidence": f"{r['percentage']:.2f}",
                        }  # Türkçe adları gönder
                        for r in results
                    ],
                }
            )
        else:
            return jsonify({"success": False, "error": "Tahmin yapılamadı"}), 500

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/health")
def health():
    """Sağlık kontrolü"""
    return jsonify({"status": "healthy", "model_loaded": model is not None})


if __name__ == "__main__":
    # Model yükle
    try:
        model_path = load_model()
        print(f"🚀 Server başlatılıyor...")
        print(f"📱 Website: http://localhost:5000")
        app.run(debug=True, host="0.0.0.0", port=5000)
    except Exception as e:
        print(f"❌ Hata: {e}")
        print("Model dosyalarını kontrol edin!")
