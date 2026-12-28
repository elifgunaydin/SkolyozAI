# SkolyozAI

Omurga röntgenlerinden Cobb açısını otomatik hesaplayan yapay zeka destekli skolyoz ön değerlendirme sistemi. Bir Flask web sunucusu ile React Native (Expo) mobil uygulamasından oluşur.

> Bu proje akademik amaçlıdır. Tıbbi cihaz değildir, sonuçları tanı yerine geçmez.

## Nasıl çalışır?

1. **Tespit:** YOLOv8 omurga bölgesini bulur ve görüntüyü kırpar.
2. **Düzeltme:** Eğik veya baş aşağı duran görüntü OpenCV ile düzeltilir.
3. **Ön işleme:** Kontrast CLAHE ile artırılır, görüntü 512×512 boyutuna getirilir.
4. **Segmentasyon:** Çok görevli U-Net omurların maskesini çıkarır.
5. **Ölçüm:** Her omurun eğimi bulunur. En büyük ve en küçük eğim arasındaki fark Cobb açısını verir.

| Cobb açısı | Sınıf |
|---|---|
| < 10° | Normal |
| 10° – 25° | Hafif |
| 25° – 40° | Orta |
| 40° – 80° | Şiddetli |
| ≥ 80° | Çok şiddetli |

## Özellikler

- **Web:** Kayıt ve giriş, doktor/hasta rolleri, röntgen yükleme, geçmiş analizler ve hasta arama
- **Mobil:** Kamera, galeri veya dosyadan yükleme, analiz geçmişi ve sonuca göre bilgilendirme
- **REST API:** Mobil uygulamanın kullandığı `POST /api/analyze` uç noktası

## Teknolojiler

| Katman | Kullanılanlar |
|---|---|
| Yapay zeka | PyTorch, Ultralytics YOLOv8, OpenCV, Albumentations |
| Web sunucusu | Flask, Flask-Login, SQLAlchemy |
| Mobil | React Native, Expo, TypeScript |
| Veri | Supabase (PostgreSQL, Storage, Auth) |
| Test | pytest, Jest, Locust |

## Klasör yapısı

```
├── web/                  Flask sunucusu ve yapay zeka modülü
│   ├── app.py            Sayfalar ve REST API
│   ├── ai_engine.py      Modeller ve Cobb açısı hesabı
│   ├── preprocessing.py  Görüntü ön işleme
│   ├── models.py         Veritabanı tabloları
│   ├── scripts/          Doğruluk ve yük testleri
│   ├── tests/            Otomatik testler
│   └── weights/          Model ağırlıkları (repoda yok)
└── mobile/               Expo uygulaması
    ├── app/              Ekranlar
    ├── services/         Supabase bağlantısı
    └── tests/            Otomatik testler
```

## Kurulum

Gerekenler: Python 3.13, Node.js ve bir Supabase projesi. Supabase projesinde `images` adlı bir Storage bucket'ı bulunmalıdır.

### Web sunucusu

```bash
cd web
python -m venv venv
venv\Scripts\activate        # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
copy .env.example .env       # Linux/macOS: cp
python app.py
```

`.env` dosyasını doldurun ve model dosyalarını [`web/weights`](web/weights/README.md) klasörüne koyun. Uygulama `http://127.0.0.1:5000` adresinde açılır.

### Mobil uygulama

```bash
cd mobile
npm install
copy .env.example .env       # Linux/macOS: cp
npx expo start
```

Telefonla denemek için `web/.env` içinde `HOST=0.0.0.0` yapın, `mobile/.env` içine bilgisayarın yerel IP adresini yazın.

## API

`POST /api/analyze` isteği, `file` alanında bir görüntü bekler (`multipart/form-data`).

```json
{
  "success": true,
  "data": {
    "cobb_angle": "27.40",
    "diagnosis": "Orta Derece Skolyoz",
    "diagnosis_color": "#e67e22",
    "analyzed_image_url": "data:image/jpeg;base64,...",
    "segmented_image_url": "data:image/jpeg;base64,...",
    "preprocessed_image_url": "data:image/jpeg;base64,..."
  }
}
```

## Testler

```bash
cd web && pip install -r requirements-dev.txt && pytest
cd mobile && npm test
```

Etiketli bir test kümesinde MAE ve RMSE hesaplamak için:

```bash
cd web
python scripts/evaluate_api.py --images <klasör> --labels <Cobb.txt>
```

## Bilinen sınırlamalar

- `/api/analyze` kimlik doğrulaması istemez, bu haliyle internete açılmamalıdır.
- Mobil uygulamadaki doktor kodu istemci tarafında denetlenir, güvenlik önlemi sayılmaz.
- Görüntüler herkese açık bağlantılarla sunulur. Gerçek hasta verisi için özel bucket ve imzalı bağlantı gerekir.
- Hiç omur bulunamayan görüntülerde açı 0° döner.

## Geliştirici

Elif Günaydın
