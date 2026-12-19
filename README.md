# Eşya Durum Denetimi

Gönderim ve teslim görüntülerinde eşyanın görünen durumunu karşılaştıran Görüntü İşleme dersi projesi.

## Çalıştır

```powershell
py -3 -m pip install -r requirements.txt
py -3 -m streamlit run app.py
```

## Bu sürümde

Fotoğraf karşılaştırması iki çekimi hizalar ve ortak nesne yüzeyindeki olası farklılıkları gösterir. Kamera veya JPG/PNG yükleme seçeneğini kullan.

Kamera çekimlerinden imzalı ZIP oluşturabilir ve paketin bütünlüğünü Kanıt doğrula ekranında inceleyebilirsin.

## Sentetik demo

Bu iki görsel programla üretildi. İlk kare sağlam bir yüzeyi, ikinci kareye eklenen çizgi ise kontrollü bir yapısal değişimi temsil eder.

| Önce | Sonra |
| --- | --- |
| ![Çizgisiz sentetik yüzey](demo-once.png) | ![Sentetik çizik eklenmiş yüzey](demo-sonra.png) |

Önce fotoğrafının kaynağı olarak **Fotoğraf yükle** seç ve `demo-once.png` dosyasını aç. **Sonra çekimine geç** düğmesine bas. Sonra fotoğrafı olarak `demo-sonra.png` dosyasını yükle ve **Ortak alanı analiz et** düğmesine bas. Beklenen bulgu **İnce çizik veya çatlak adayı**.
