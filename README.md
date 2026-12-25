# Eşya Durum Denetimi

Eşya yolda mı hasar gördü? Gönderici eşyayı yola çıkmadan önce, alıcı teslim alırken fotoğraflar. Uygulama iki tarafın fotoğraflarını karşılaştırır ve **yeni oluşan izleri işaretler**.

Görüntü İşleme dersi projesi · Python, OpenCV, NumPy, Streamlit

![Altı adımda karşılaştırma: önce, sonra, ayırma, hizalama, benzerlik haritası ve işaretli sonuç](docs/gorseller/adimlar.jpg)

*Gerçek deneme: farenin üstüne iki parça bez kondu. Alıcı fotoğrafı başka uzaklıktan çekildi, program iki parçayı da buldu.*

## Neler yapıyor?

- **Gönderici ve alıcı akışı:** Altı yüz sırayla çekilir. Gönderici bir kod ve QR alır, alıcı bu kodla aynı yüzleri çeker.
- **Fark bulma:** Her yüz için *Değişim bulunmadı*, *Kısmen incelendi*, *Yakından bak*, *Olası hasar* veya *Karşılaştırılamadı* yazar.
- **Video ile doğrulama:** İki kısa videodan benzer kareleri seçip karşılaştırır.
- **İmzalı rapor:** Fotoğraflar SHA-256 ve HMAC-SHA256 ile kilitlenir. Sonradan değiştirilen rapor anlaşılır.
- **Telefonda kullanım:** Telefon kamerasıyla çekilir, hesaplama bilgisayarda yapılır.

<p align="center"><img src="docs/gorseller/ekranlar.jpg" alt="Ana sayfa ve teslim sonucu ekranları" width="560"></p>

## Altı yüzün sonucu

Her çiftin solunda göndericinin fotoğrafı, sağında alıcının fotoğrafındaki işaretler var. Farenin üstüne bez parçaları konmuştu; altı yüzün hepsinde işaretlendi.

![Farenin üst, alt, ön, arka, sol ve sağ yüzlerinin önce fotoğrafı ve işaretli sonucu](docs/gorseller/alti-yuz.jpg)

Bez gerçek bir hasar değildir. Program yeni bir şey olduğunu görür, ama bunun bez, leke veya çizik olduğunu her zaman ayıramaz. Bu yüzden bazı sonuçlarda "Yeni iz veya eklenen parça", bazılarında "Çizik" yazabilir.

## İndirme ve çalıştırma

1. Bu sayfada **Code → Download ZIP** ile indir ve klasöre çıkar. Yapay zekâ modeli de içindedir, ayrıca indirme gerekmez.
2. [Python](https://www.python.org/downloads/) 3.13 veya üstünü kur.
3. Klasörde terminal açıp şunları çalıştır:

```powershell
py -3 -m pip install -r requirements.txt
py -3 -m streamlit run app.py
```

Tarayıcıda açılmazsa <http://localhost:8501> adresine git. Windows'ta sonraki açılışlarda `Laptopta-Ac.bat` dosyasına çift tıklamak yeter.

**Hızlı deneme:** *Deneme çekimi* ekranında **Fotoğraf yükle** seç. Önce için `examples/demo-once.png`, sonra için `examples/demo-sonra.png` dosyasını yükle. Beklenen sonuç bir ince çiziktir.

**Telefonda açma:** `Telefonda-Ac.bat` bir QR kod gösterir. Bunun için [cloudflared](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/) programını indirip `araclar/cloudflared.exe` olarak koymak gerekir. Görüntüler Cloudflare üzerinden bilgisayara gelir; adres her açılışta değişir.

## Nasıl çalışıyor?

**Ana kod bloğu [`vision.py`](vision.py) içindeki `compare_photos()` fonksiyonudur.** Bütün adımları o yönetir:

| Adım | Yöntem | Neden? |
| --- | --- | --- |
| 1. Ürünü ayır | GrabCut, bağlı bileşenler | Zemindeki değişiklikler hasar sanılmasın |
| 2. Hizala | SIFT, RANSAC, homografi | Kimse aynı açıdan iki kez çekemez |
| 3. Ortak alanı al | Maskelerin kesişimi | Yalnız iki fotoğrafta da görünen yer karşılaştırılır |
| 4. Yeni izi ara | Canny, uzaklık dönüşümü, morfoloji | Çizik, bozulma ve kopan kenar adayları bulunur |
| 5. Benzerini ara | DINOv2 yüzey parçaları | Açı yüzünden kayan kenarlar elenir |
| 6. İşaretle | Kontur çizimi | Kullanıcı nereye bakacağını görür |

**Benzerini ara** adımı projenin en önemli parçasıdır. Ürün 37×37 parçaya bölünür. Yeni fotoğraftaki her parça, önceki fotoğrafta yakınındaki en benzer parçayı arar. Kayan bir kenar benzerini bulur, yeni bir çizik bulamaz.

Güvenilir hizalama yapılamazsa program tahmin yürütmez, yeniden çekim ister. Model dosyası yoksa yalnız klasik OpenCV kurallarıyla çalışır.

## Deneme sonuçları

| Deneme | Sonuç |
| --- | --- |
| Otomatik testler | 54 / 54 geçti |
| Hasar var mı, yok mu? (çoğu yapay hasar) | 29 / 32 doğru |
| Üstü örtülmüş mü? | 17 / 19 doğru |
| Açısı veya ölçeği değiştirilmiş, hasarsız ürün | 47 / 56 doğru |
| Gerçek hasarlı ürünler | 121 çiftin 84'ünde bulundu, 29'unda kaçtı, 8'inde karar verilemedi |
| Gerçek hasarsız ürünler | 80 çiftin 12'sinde yanlış işaret |

Son iki satır RAD veri setindeki 10 üründen kurulan çiftlerdir; ürünün pozu değiştiği için karşılaştırılamayan 29 hasarlı çift sayılmadı. **Bu sayılar yalnız bu denemelere aittir, genel bir doğruluk oranı değildir.**

Süre bilgisayara göre değişir. Geliştirme bilgisayarında altı yüz yaklaşık yarım dakika, iki kısa video 38 saniye sürdü.

## Neyi yapamıyor?

- Bez, leke ve gerçek hasarı her zaman ayıramaz.
- Açı çok değişirse karşılaştıramaz.
- Kulaklık gibi parçaları dönen veya elde tutulan eşyada hasar yokken de işaret koyabilir.
- Zeminle aynı renkteki ürünü zor ayırır.
- İmza, fotoğrafın sonradan değişmediğini gösterir; çekimden önce kurulmuş bir sahneyi anlayamaz.

Sonuç kesin bir hasar kararı değildir. Program bakılacak yeri gösterir, son kararı insan verir.

**İyi sonuç için:** Eşyayı düz, desensiz ve farklı renkte bir zemine koy. Tamamı kadrajda olsun. İkinci çekimi aynı açıdan ve benzer uzaklıktan yap.

## Dosyalar

| Dosya | Görevi |
| --- | --- |
| `vision.py` | Ayırma, hizalama ve fark arama; ana blok burada |
| `change_map.py`, `surface_model.py` | Benzerlik haritası ve DINOv2 modeli |
| `product_outline.py`, `patch_alignment.py` | Ürün sınırını düzeltme ve yedek hizalama |
| `cover_learning.py`, `damage_learning.py` | Örtülme ve hasar türü için küçük sinir ağları |
| `product_recognition.py` | Ürün adını önerir (108 ad) |
| `video_analysis.py` | Videodan kare seçme ve eşleştirme |
| `app.py`, `shipment_pages.py`, `comparison_pages.py` | Ekranlar |
| `shipments.py`, `evidence.py` | Gönderi kayıtları, imza ve rapor |
| `laptop.py`, `telefon.py` | Açılış programları |
| `training/`, `evaluation/`, `tests/` | Eğitim, ölçüm ve test kodları |

Testleri çalıştırmak için:

```powershell
py -3 -m unittest discover -v
```

Gönderiler ve fotoğraflar yalnız bilgisayardaki `gonderiler/` klasöründe tutulur. İmza anahtarı `.private/` klasöründedir; paylaşılmamalıdır.

## Modeller ve kaynaklar

- [DINOv2-small](https://huggingface.co/facebook/dinov2-small) (Meta AI, Apache-2.0) hazır modeldir. Ürün adı katmanı, örtülme ağı ve hasar türü ağı bu projede eğitildi; son ikisinin eğitim görüntüleri yapaydır. Ayrıntılar: [`models/KAYNAKLAR.md`](models/KAYNAKLAR.md)
- Benzer bir fikir: [AnomalyDINO](https://arxiv.org/abs/2405.14529v3), sağlam örneklere bakarak hatalı parçaları arar.
- Denemelerde [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) ve RAD veri setlerinden görüntüler de kullanıldı; bu depoda dağıtılmaz.

[Resimli proje sunumu (PDF)](docs/Esya-Durum-Denetimi-Tanitim.pdf)
