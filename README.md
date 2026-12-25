# Eşya Durum Denetimi

Bu proje, Görüntü İşleme dersi kapsamında hazırlanmıştır. Uygulama, bir eşyanın gönderilmeden önce ve teslim alındıktan sonra çekilen fotoğraflarını karşılaştırır ve iki çekim arasında oluşan değişiklikleri işaretler.

İkinci el alışverişte ürün hasarlı çıktığında, hasarın gönderimden önce mi yoksa taşıma sırasında mı oluştuğunu belirlemek zordur. Projenin amacı, ürünün iki farklı zamandaki durumunu kayıt altına almak ve karşılaştırmayı kolaylaştırmaktır.

Projede Python, OpenCV, NumPy ve Streamlit kullanılmıştır.

![Karşılaştırmanın altı adımı](docs/gorseller/adimlar.jpg)

Yukarıdaki örnekte farenin üzerine iki bez parçası yerleştirilmiş ve ikinci fotoğraf daha uzaktan çekilmiştir. Program her iki parçayı da işaretlemiştir.

## Uygulamanın özellikleri

- Gönderici, ürünün altı yüzünü fotoğraflar ve uygulamadan bir gönderi kodu alır. Alıcı bu kodla gönderiyi açar ve aynı yüzleri yeniden fotoğraflar.
- Her yüz ayrı ayrı karşılaştırılır ve sonucu ayrı gösterilir.
- Fotoğraf yerine iki kısa video da karşılaştırılabilir. Program, videolardan birbirine benzeyen kareleri seçer.
- Teslim sonunda iki tarafın fotoğraflarını içeren bir rapor oluşturulur. Rapor imzalandığı için üzerinde sonradan yapılan değişiklikler tespit edilebilir.
- Uygulama telefondan da kullanılabilir. Fotoğraflar telefonla çekilir, hesaplama bilgisayarda yapılır.

<p align="center"><img src="docs/gorseller/ekranlar.jpg" alt="Uygulamanın ana sayfası ve sonuç ekranı" width="560"></p>

## Örnek sonuçlar

Aşağıda farenin altı yüzü için alınan sonuçlar yer almaktadır. Her çiftte soldaki görüntü ilk çekimi, sağdaki görüntü ise ikinci çekimde işaretlenen bölgeleri gösterir.

![Farenin altı yüzü için karşılaştırma sonuçları](docs/gorseller/alti-yuz.jpg)

Altı yüzün tamamında bez parçaları işaretlenmiştir. Bez gerçek bir hasar değildir; ancak program eklenen bir parçayı çizik veya yüzey bozulmasından her zaman ayırt edemez. Bu nedenle bazı yüzlerde bez, "çizik" ya da "yüzey bozulması" olarak adlandırılmıştır.

## Kurulum

1. Bu sayfadaki **Code** düğmesine basın, **Download ZIP** seçeneğiyle projeyi indirin ve bir klasöre çıkarın. Gerekli model dosyaları projenin içindedir.
2. Bilgisayarınızda yoksa [Python](https://www.python.org/downloads/) 3.13 veya daha yeni bir sürümü kurun.
3. Proje klasöründe bir terminal açın ve aşağıdaki komutları çalıştırın:

```powershell
py -3 -m pip install -r requirements.txt
py -3 -m streamlit run app.py
```

Uygulama tarayıcıda kendiliğinden açılmazsa <http://localhost:8501> adresine gidin. Windows'ta uygulamayı daha sonra `Laptopta-Ac.bat` dosyasıyla da başlatabilirsiniz.

Uygulamayı denemek için **Deneme çekimi** ekranında **Fotoğraf yükle** seçeneğini kullanabilirsiniz. İlk fotoğraf için `examples/demo-once.png`, ikinci fotoğraf için `examples/demo-sonra.png` dosyasını seçin. Bu örnekte ince bir çiziğin işaretlenmesi beklenir.

### Telefondan kullanım

`Telefonda-Ac.bat` dosyası çalıştırıldığında ekrana bir QR kod gelir. Bu özellik için [cloudflared](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/) programının indirilip `araclar/cloudflared.exe` konumuna yerleştirilmesi gerekir. Telefonda çekilen fotoğraflar Cloudflare üzerinden bilgisayara aktarılır.

## Çalışma yöntemi

Karşılaştırmanın tamamı [`vision.py`](vision.py) dosyasındaki `compare_photos()` fonksiyonu tarafından yürütülür. Fonksiyon sırasıyla şu işlemleri yapar:

1. **Ürünün ayrılması:** GrabCut algoritmasıyla ürün arka plandan ayrılır. Böylece arka plandaki farklılıklar sonucu etkilemez.
2. **Hizalama:** İki fotoğraftaki ortak noktalar SIFT ile bulunur, hatalı eşleşmeler RANSAC ile elenir. Ardından ikinci fotoğraf, birinci fotoğrafla aynı konuma getirilir.
3. **Ortak alanın belirlenmesi:** Yalnızca iki fotoğrafta da görünen bölge karşılaştırmaya alınır.
4. **Değişikliklerin aranması:** Canny kenar bulma, uzaklık dönüşümü ve morfolojik işlemlerle yeni çizgiler, yüzey bozulmaları ve kenar kayıpları aranır.
5. **Benzerlik kontrolü:** Ürün yüzeyi küçük parçalara bölünür. İkinci fotoğraftaki her parça için birinci fotoğrafın yakın bölgesinde benzer bir parça aranır. Benzeri bulunan parçalar, yalnızca kamera açısı değiştiği için farklı görünüyor kabul edilir ve elenir. Bu adımda hazır DINOv2 modeli kullanılır.
6. **Sonucun gösterilmesi:** Kalan bölgeler fotoğraf üzerinde işaretlenir.

İki fotoğraf güvenilir biçimde hizalanamazsa program sonuç üretmez ve fotoğrafın yeniden çekilmesini ister.

## Test sonuçları

| Test | Sonuç |
| --- | --- |
| Otomatik yazılım testleri | 54 testin tamamı başarılı |
| Hasar olup olmadığının belirlenmesi (çoğu yapay hasar) | 32 denemenin 29'u doğru |
| Yüzeyin örtülüp örtülmediğinin belirlenmesi | 19 denemenin 17'si doğru |
| Açısı veya boyutu değiştirilmiş hasarsız ürünler | 56 denemenin 47'si doğru |
| Hasarlı gerçek ürünler | 121 çiftin 84'ünde hasar bulundu, 29'unda bulunamadı, 8'inde sonuca varılamadı |
| Hasarsız gerçek ürünler | 80 çiftin 12'sinde hatalı işaretleme yapıldı |

Son iki satırdaki görüntüler, RAD veri setindeki 10 üründen alınmıştır. Ürünün duruşu değiştiği için karşılaştırmaya uygun olmayan 29 hasarlı çift değerlendirmeye katılmamıştır. Bu değerler yalnızca yapılan testleri yansıtır ve genel bir doğruluk oranı olarak yorumlanmamalıdır.

Geliştirme sırasında kullanılan bilgisayarda altı yüzün karşılaştırılması yaklaşık 30 saniye, iki kısa videonun karşılaştırılması ise 38 saniye sürmüştür.

## Sınırlılıklar

- Eklenen parça, leke ve gerçek hasar her zaman birbirinden ayırt edilemez.
- İki çekimin açısı birbirinden çok farklıysa karşılaştırma yapılamayabilir.
- Kulaklık gibi hareketli parçaları olan ürünlerde veya ürün elde tutulduğunda hatalı işaretleme yapılabilir.
- Arka planla aynı renkteki ürünler doğru ayrılamayabilir.
- İmza, raporun sonradan değiştirilip değiştirilmediğini gösterir. Fotoğraf çekilmeden önce ürüne yapılan müdahaleleri göstermez.

Program kesin bir hasar kararı vermez. İşaretlenen bölgelerin kullanıcı tarafından incelenmesi gerekir.

Daha doğru sonuç almak için ürün, kendisinden farklı renkte, düz ve desensiz bir zemine konulmalı ve tamamı fotoğrafa sığdırılmalıdır. İkinci çekim, ilk çekimle aynı açıdan ve benzer uzaklıktan yapılmalıdır.

## Proje dosyaları

| Dosya | Görevi |
| --- | --- |
| `vision.py` | Ürünün ayrılması, hizalama ve değişikliklerin bulunması |
| `change_map.py`, `surface_model.py` | Benzerlik kontrolü ve DINOv2 modelinin çalıştırılması |
| `product_outline.py`, `patch_alignment.py` | Ürün sınırının düzeltilmesi ve yedek hizalama yöntemi |
| `cover_learning.py`, `damage_learning.py` | Örtülme ve hasar türü tahmini |
| `product_recognition.py` | Ürün türünün tahmin edilmesi |
| `video_analysis.py` | Videodan kare seçilmesi ve karelerin eşleştirilmesi |
| `app.py`, `shipment_pages.py`, `comparison_pages.py` | Kullanıcı arayüzü |
| `shipments.py`, `evidence.py` | Gönderi kayıtları, imzalama ve rapor |
| `laptop.py`, `telefon.py` | Uygulamanın bilgisayarda ve telefonda açılması |
| `training/`, `evaluation/`, `tests/` | Eğitim, ölçüm ve test kodları |

Testler aşağıdaki komutla çalıştırılabilir:

```powershell
py -3 -m unittest discover -v
```

Gönderi kayıtları bilgisayardaki `gonderiler/` klasöründe, imza anahtarı ise `.private/` klasöründe saklanır. İmza anahtarı başkalarıyla paylaşılmamalıdır.

## Kullanılan modeller ve kaynaklar

- [DINOv2-small](https://huggingface.co/facebook/dinov2-small), Meta AI tarafından geliştirilmiş hazır bir modeldir (Apache-2.0). Ürün türü, örtülme ve hasar türü tahmini için kullanılan küçük modeller bu proje kapsamında eğitilmiştir. Örtülme ve hasar türü modellerinin eğitiminde yapay görüntüler kullanılmıştır. Ayrıntılı bilgi [`models/KAYNAKLAR.md`](models/KAYNAKLAR.md) dosyasındadır.
- Benzerlik kontrolünde kullanılan yaklaşımın bir örneği [AnomalyDINO](https://arxiv.org/abs/2405.14529v3) çalışmasında yer almaktadır.
- Testlerde [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) ve RAD veri setlerinden görüntüler de kullanılmıştır. Bu görüntüler projeyle birlikte dağıtılmamaktadır.

Projenin sunumuna [bu bağlantıdan](docs/Esya-Durum-Denetimi-Tanitim.pdf) ulaşabilirsiniz.
