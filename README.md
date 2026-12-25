# Eşya Durum Denetimi

Görüntü İşleme dersi için Python, OpenCV ve Streamlit prototipi. Gönderici eşyayı yola çıkmadan, alıcı teslim alırken fotoğraflar; uygulama iki tarafın aynı yüzlerini karşılaştırır. Karşılaştırmayı aynı ürün yüzeyinin iki çekimde örtüşen bölümüne sınırlar.

## Yeni: açı değişimine dayanıklı "benzerini ara" haritası

Kamera biraz kayınca ürünün kenarları ve yazıları yer değiştirir; eski kurallar bunları hasar sanabiliyordu. Yeni adımda "sonra" fotoğrafının her küçük parçası şunu sorar: *Önceki fotoğrafta yakınımda bana benzeyen bir yer var mı?* Kayan bir kenarın benzeri birkaç parça ötede bulunur. Yeni bir çizik, leke veya delik benzerini bulamaz.

- `surface_model.py` hazır DINOv2-small modelini OpenCV ile laptopta çalıştırır ve her parçayı sayılarla tarif eder.
- `change_map.py` benzerini arar ve 0–100 arası "yenilik" haritası çıkarır. Optik akışla açının değişip değişmediğini de ölçer.
- `patch_alignment.py` SIFT ve sınır hizalaması başarısızsa parçaları eşleyip RANSAC ile hizalar. Bu durumda sonuç kısmi sayılır.
- `product_outline.py` ürünü kendi gölgesinden ayırır. Düzeltme yalnız çizgi daha keskin bir kenara taşınıyorsa kabul edilir, çünkü gölgenin kenarı yumuşak, ürünün kenarı keskindir.
- Model dosyası yoksa uygulama önceki kurallarla çalışır.

Ölçüm: RAD veri setindeki gerçek ürün fotoğraflarından kurulan çiftler. Ayarlar 8 üründe seçildi; aşağıdaki sayılar ayar sırasında kullanılmayan **10 başka üründendir**. "Gölgeli masa" satırlarında arka plan ve gölge programla eklendi. Karşılaştırılamayacak çiftler (ürünün pozu değişmiş) sayılmadı.

| Görülmemiş çiftler | Önceki sürüm | Bu sürüm |
| --- | --- | --- |
| Hasarsız, açı değişmiş: yanlış alarm | 33 / 50 | 14 / 50 |
| Hasarsız, gölgeli masa: yanlış alarm | 16 / 50 | 0 / 50 |
| Hasarsız, ışık değişmiş: yanlış alarm | 1 / 50 | 0 / 50 |
| Hasarlı: bulunan | 76 / 138 | 96 / 138 |
| Hasarlı, gölgeli masa: bulunan | 11 / 34 | 18 / 34 |
| Ezilmiş: bulunan (yukarıdakilerin içinde) | 12 / 21 | 7 / 21 |
| Hasarlı: temiz sanılıp kaçırılan (kalanlar "belirsiz" çıktı) | 15 / 138 | 33 / 138 |

**Bir daha bak uyarısı:** Harita kesin bulgu sınırının altında ama belirgin bir fark görürse "temiz" yerine sarı çerçeveyle uyarır. Aynı 10 üründe, kaçan 43 hasarın 14'ünde doğru yeri gösterdi; temiz bulunan 135 hasarsız çiftin 7'sinde gereksiz uyardı. Videoda gösterilmez. **Benzerlik haritası** bölümü haritayı renkli gösterir.

**Benzer çalışmalar:** Parçanın en yakın benzerini DINOv2 özellikleriyle arama fikri literatürde vardır; örneğin [AnomalyDINO](https://arxiv.org/abs/2405.14529v3) sağlam örneklerle arama yapar. Bu projedeki katkı, bunu hizalanmış tek bir önce/sonra çiftinde yakın çevreyle sınırlı arama, açı ölçümü, gölge ayırma ve klasik kenar kurallarıyla birleştirmektir.

Bilinen eksik: ürünün bütünü ezilince şekil değişimi açı değişimine benzer ve bu sürüm onu öncekinden **daha sık kaçırır**. Uygulama açı değişimi gördüğünde bunu yazar. Sayılar bu ölçüm kümesine aittir, genel doğruluk oranı değildir.

## Geliştirme dalı: öğrenilen örtülme sınıflandırması

Bu dal, önce/sonra görüntülerinin ortak alanındaki değişim adaylarını ikinci bir yöntemle değerlendirir. OpenCV renk farkı, kontur, kenar ve doku özelliklerinden 16 sayısal değer çıkarır. NumPy ile eğitilen 16 girişli, 24 gizli nöronlu ve tek çıkışlı bir sinir ağı, bölgenin ek malzeme/örtülme olma olasılığına ilişkin bir skor üretir. Yüksek model skoru ve ayrıca yeterli görsel kanıt gerektiğinde örtülmüş alan yapısal analizden çıkarılır. Dikdörtgen örtüler için mevcut kural tabanlı yöntem korunur. Model dosyası bulunmadığında uygulama mevcut kurallarla çalışır.

Eğitim ve değerlendirme:

```powershell
py -3 -m training.train_cover_model
py -3 -m evaluation.evaluate_cover_model
py -3 -m unittest discover -v
```

- Eğitim görüntüleri programla oluşturulur. Kutu, telefon, fare ve şişe biçimleri kullanılır. Klavye, kulaklık ve kâğıt biçimleri eğitim dışında tutulur. Her örneğin eklenen örtü, çizik/bozulma veya ışık değişimi etiketi üretim sırasında bilinir.
- Eğitilmiş model `models/cover-model.npz` dosyasındadır. `evaluation/results/cover-model-metrics.json` aday düzeyindeki sonuçları içerir. 343 eğitim adayı ve 128 bağımsız sentetik test adayında, 43/48 örtülme adayı bulunmuştur; 80 diğer adayın hiçbiri örtülme olarak sınıflandırılmamıştır.
- `evaluation/results/cover-pipeline-metrics.json` tüm fotoğraf karşılaştırma akışındaki 19 kontrollü senaryoyu içerir. Yalnız kurallarla 13, öğrenilen sınıflandırma ile 17 senaryo beklenen sınıfa ulaştı. Küçük kart, yuvarlak örtü, şişe ve metal somundaki sentetik örtüler düzeldi. Vida üzerindeki örtü kaçırıldı ve klavye görüntüsü segmentasyonda belirsiz kaldı.
- Ek yerel testler var olan gerçek ürün görüntülerine kontrollü değişiklik ekler. Kaynak görüntüleri eğitim modeline katılmaz ve bu depoda dağıtılmaz. Örnek veri erişim kaynağı aşağıdaki MVTec AD ve Wikimedia bağlantılarıdır. Benzer görsellere erişimi olanlar `py -3 -m evaluation.evaluate_cover_model --real-samples KLASOR` ile ek denemeleri yapabilir.
- Bu sonuçlar sınırlı ve çoğunlukla sentetik örneklerin ölçümüdür. Gerçek hasar doğruluğunu, her ürün türünü veya fiziksel örtülmeler için genel başarı oranını temsil etmez. Model örtülme adaylarını değerlendirir. Çizik, çatlak ve kenar kaybı konusunda OpenCV'nin mevcut yapısal analizi çalışır.

## Geliştirme dalı: öğrenilen hasar türleri

Örtülme modeline ek olarak ikinci bir sinir ağı, OpenCV'nin bulduğu hasar adaylarından 22 özellik çıkarır. Bunlar kontur geometrisi, maske kaybı, gri seviye farkı, renk ve kenar bilgisi içerir. 32 gizli nöronlu ağ dört sınıfı ayırmayı öğrenir: görünüm farkı, çizik/çatlak, ezilme ve yırtılma. Yüksek skorlu ve mevcut görsel kanıtlarla tutarlı tür, fotoğraf/video bulgusunun yanında öneri olarak gösterilir.

Ezilme için ayrıca karşıt yönlü yerel gölgeleme (aydınlık ve koyu bölgenin beraberliği) aranır. Yeni bir aday eklenmesi için ortak görünüm en az %95, hizalama yeterli ve model skoru en az 0,90 olmalıdır. Bu sınır, farklı açılardan görünen 3B yüzeylerin hatalı ezilme üretmesini azaltır. Kural tabanlı bulgular korunur. Öğrenilen örtülme ve hasar modelleri dosyaları mevcut değilse uygulamanın OpenCV tabanlı analizi çalışır.

```powershell
py -3 -m training.train_damage_model
py -3 -m evaluation.evaluate_damage_model
py -3 -m unittest discover -v
```

- Eğitimde 762 etiketli sentetik bölge (gerçek çıkışa benzetilmiş OpenCV adayları dahil) kullanıldı. Eğitimden ayrı klavye, kulaklık ve kâğıt biçimlerinde 292 adayın 280'i doğru sınıflandırıldı, 4'ü yanlış sınıflandırıldı, 8'inde model eşiği sağlanmadı. `evaluation/results/damage-model-metrics.json` ayrıntılı sınıf matrisi ve yeni ezilme eşiği kontrolünü içerir.
- Fotoğraf akışında 32 kontrollü senaryoda doğru hasar-var/yok sonucu 26'dan 29'a, beklenen hasar türünün bulunması 23 hasarlı senaryoda 10'dan 20'ye çıktı. `evaluation/results/damage-pipeline-metrics.json` her denemeyi içerir. Burada önceki örtülme modeli her iki sürümde de açıktır. Şişe, metal somun ve vida gerçek fotoğraflarına yapay çizik, gölgeleme ve kenar kaybı eklenmiş denemeler ile kullanıcı çekimlerinden bilinen peçete yırtığı ve değişmeyen cihaz örnekleri kullanıldı. Kaynak fotoğraflar depoya gönderilmedi.
- Metal somunda zayıf ezilme ve vidada küçük kenar kaybı kaçırılabilir. Tam kadrajı kaplayan klavye fotoğrafında nesne ayrımı belirsiz kalmıştır. Sentetik hasar ve görüntüdeki gölgeleme gerçek fiziksel ezilme derinliğini ölçmez. Model skoru kalibre edilmiş doğruluk olasılığı değildir. Gerçek ürünlerin etiketlenmiş çok sayıda önce/sonra çekimiyle daha kapsamlı doğrulama gerekir.

## Proje klasörleri

- Kök klasörde uygulama ve görüntü işleme modülleri bulunur. Streamlit giriş noktası `app.py` dosyasıdır.
- `models/` yalnız eğitilmiş model ağırlıklarını ve model lisansını içerir.
- `training/` modellerin tekrar üretilebilen eğitim kodlarını içerir.
- `evaluation/` değerlendirme kodları, `evaluation/results/` ise test ölçümleridir.
- `tests/` otomatik testler, `examples/` sentetik fotoğraf çifti ve `docs/` resimli proje tanıtımı için kullanılır.

## Windows ve VS Code

Proje klasörünü VS Code'da aç. İlk kurulum ve çalıştırma için terminalde şunları çalıştır:

```powershell
py -3 -m pip install -r requirements.txt
py -3 -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Sonraki başlatmalarda ikinci komut yeterli. Tarayıcıda [http://127.0.0.1:8501](http://127.0.0.1:8501) adresini aç. 8501 üzerinde aynı proje çalışıyorsa sayfayı yenile veya o işlemi aynı komutla yeniden başlat.

## Laptopta tek tıkla açma

`Laptopta-Ac.bat` dosyasına çift tıkla. Uygulama tarayıcıda açılır; zaten çalışıyorsa yalnız sayfası açılır. Bitince siyah pencereyi kapat.

## Telefonda kullanma

`Telefonda-Ac.bat` dosyasına çift tıkla ve açılan QR kodu telefonun kamerasıyla okut. Kamera, fotoğraf ve video yükleme telefonda çalışır; hesaplama laptopta yapılır.

- Telefon tarayıcıları kamerayı yalnız HTTPS adreste açar. `telefon.py` bunun için geçici bir [Cloudflare tüneli](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/do-more-with-tunnels/trycloudflare/) kurar. `cloudflared.exe` dosyası `araclar/` klasöründe olmalıdır; depoda dağıtılmaz.
- Görüntüler Cloudflare üzerinden laptopa gelir. Giriş kodu QR'ın içindedir, adresi paylaşma.
- Pencereyi kapatınca adres kapanır. Her açılışta adres ve kod değişir.

## Video ile inceleme

- **Video ile doğrula** ekranına önce ve sonra videolarını yükle, ardından **Videoları incele** düğmesine bas.
- Her klip için 6–12 saniye önerilir. Sınır 20 saniye ve 64 MB. Fotoğraflar telefon galerisinden 40 MB'a kadar yüklenebilir; 20 megapikselden büyük olanlar uzun kenarı 3000 piksel olacak biçimde küçültülür. MP4/H.264 en uyumlu seçenektir.
- Her videodan en çok 13 örnek kare alınır. Bulanık veya nesnesi kadraj kenarına çok yakın olan kareler ayrılır ve en fazla beş güvenilir kare çifti gösterilir. Kare seçimi video yüklenince arkada başlar. Denenen iki kısa videoda süre 114 saniyeden 38 saniyeye indi.
- Video incelemesi olası örtülmeyi ayrı işaretler. Ana sonuç birden fazla kare çiftinde aynı bölgede doğrulanan sinyalleri ve benzerlik haritasının tek karede bile çok yüksek puan verdiği yeni bölgeleri gösterir. Doğrulanamayan fark kalırsa sonuç "Değişim bulunmadı" olmaz, "Yakından bak" olur. Turkuaz işaret olası örtülmeyi gösterir. Örtünün altında ve çekimde görünmeyen yüzeyler değerlendirme dışındadır. Örtülme görülen karelerdeki farklar, örtülme sinyali olmayan başka bir kare çiftiyle desteklenmedikçe hasar adayı olarak gösterilmez. Kırpılmamış kareler sonuç ekranında açılabilir.

## Ürün türü

Uygulama ürünü önce arka plandan bulur, çevresini kırpar ve 108 ürün adı arasından tanımaya çalışır. İki fotoğrafın sonucu ortalanır. Güven %50'nin altındaysa ad yazılmaz. Ürün türü ve kontrol noktaları bölümünden profili değiştirebilirsin.

Tanıma, dondurulmuş DINOv2-small özelliklerinin üstünde eğitilen tek katmanlı bir sınıflandırıcıdır (`training/train_product_head.py` aynı yöntemi kendi fotoğraf klasöründe uygular). Eğitimde kullanılmayan 2.570 ürün kırpığında %89'una ad verdi, bunların %92'si doğruydu. Aynı türdeki sınavda önceki MobileNetV2 ürünlerin yaklaşık %9'una ad veriyordu. Cüzdan, silgi, kilit ve termos zayıftır; demlik–sürahi ve valiz–çanta karışabilir.

Modellerin ve eğitim fotoğraflarının kaynağı ile lisansları `models/KAYNAKLAR.md` dosyasındadır. Web klavye kontrolü [Joe lope, Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Computer_keyboard.jpg), CC BY-SA 4.0. Bu fotoğraf dağıtım paketine eklenmedi.

## Gönderici ve alıcı akışı

1. **Gönderiyorum.** Eşyanın adını yaz. Uygulama üst, alt, ön, arka, sol ve sağ yüzleri sırayla ister; gereksiz yüzü atlayabilirsin. Eşya kadrajdan taşıyorsa veya zeminle aynı renkteyse çekimden hemen sonra uyarır. **Gönderiyi belgele** fotoğrafları imzalayıp kilitler ve gönderi kodu ile QR verir.
2. **Teslim alıyorum.** Alıcı QR'ı okutur veya kodu yazar. Her yüzde göndericinin fotoğrafını görür ve aynı açıdan kendi fotoğrafını çeker; telefonu farklı yönde tutarsa uyarılır. Her yüzün incelemesi çekilir çekilmez arkada başlar, **Karşılaştır** sonuçları toplar.
3. **Sonuç.** Her yüz için *Değişim bulunmadı*, *Kısmen incelendi*, *Yakından bak*, *Olası hasar* veya *Karşılaştırılamadı* yazar. Ortak alan %75'in altındaysa veya eşya zeminle aynı renkteyse hasar görülmese bile *Kısmen incelendi* yazar. **Teslimi tamamla** sonucu kilitler ve iki tarafın fotoğraflarını içeren imzalı HTML raporunu hazırlar.
4. **Diğer ekranlar.** *Video ile doğrula*, *Deneme çekimi* (tek yüz, hiçbir şey kaydedilmez) ve *Rapor doğrula*.

Gönderiler `gonderiler/` klasöründe, yalnız bu bilgisayarda tutulur ve depoya eklenmez. Alıcı bağlantısı yalnız o gönderiyi açar. Üyelik yoktur: kodu bilen kişi gönderiyi teslim alabilir. Telefon adresi her açılışta değişir, gönderi kodu değişmez.

## Dosyalar ve testler

- `app.py` ana sayfayı ve ekran geçişlerini yürütür.
- `shipment_pages.py` gönderici ve alıcı ekranlarıdır; `shipments.py` gönderileri saklar, kilitler ve imzalı raporu yazar.
- `comparison_pages.py` sonuç görünümü ile deneme çekimi, video ve rapor doğrulama ekranlarıdır.
- `video_analysis.py` videoyu yerelde çözer ve eşleşen ürün karelerini seçer.
- `product_recognition.py` ürünü adlandırır ve ürün profillerini içerir.
- `vision.py` GrabCut ile nesneyi ayırır. SIFT/RANSAC ile hizalar ve az dokulu yüzeylerde sınır hizalamasını dener. Yalnız ortak alanda yapısal değişim adayları üretir. **Ana kod bloğu bu dosyadaki `compare_photos()` fonksiyonudur**; bütün karşılaştırma adımlarını o yönetir.
- `evidence.py` kamera JPEG'lerini işlenmeden saklayan ZIP, UTC kabul zamanları, SHA-256 fotoğraf özetleri ve HMAC-SHA256 kayıt doğrulaması üretir.
- `tests/test_inspection.py` yapay görüntü, paket bütünlüğü ve ekranları; `tests/test_shipments.py` gönderici–alıcı akışını, kilitlemeyi ve raporu, `tests/test_surface_map.py` benzerlik haritasını ve sınır düzeltmesini test eder. Toplam 54 test vardır.

```powershell
py -3 -m unittest discover -v
```

## Karşılaştırma sonucu

- Uygulama sırasıyla özellik tabanlı perspektif, daha kısıtlı özellik hizalaması ve nesne sınırına dayalı hizalamayı dener. Yeterli eşleşme varsa maske uyuşmazlığında yalnızca güvenilir ortak yüzeyi inceleyebilir. Kısmi sonuçta kenar kaybı değerlendirilmez. Eşya fotoğrafın kenarına değiyorsa o çekimde kenar kaybı hükmü verilmez, çünkü taşan bölüm kırılmış gibi görünür.
- Otomatik sonuç belirsizse nedeni ve iki çekimi ekranda inceleyebilirsin.
- Regresyon seti düz kutu, perspektif değişimi, maske taşması, peçetede delik ve kenar yırtığı, kulaklık biçimi, etiket ve gölge, farklı nesne, aynı dosyanın tekrarı ve yerel dosya yükleme senaryolarını kapsar.

- Gerçek kulaklık kutusu denemesinde ortak maske oranı %39,3'ten %97,5'e çıktı; güvenli analiz piksel sayısı 11.039'dan 15.597'ye yükseldi. Değişmeyen çekimde bulgu yoktu. Üst ve alt yüzeydeki kontrollü çizik örnekleri bulundu. Bu oran iki yeniden çıkarılmış maskenin örtüşmesidir; fiziksel nesnenin tamamının incelendiğini göstermez.
- Yakın çekimlerde büyük maske farkı olduğunda kenar konturları ve GrabCut iki görüntüde bağımsız olarak nesnenin ortak iç yüzeyini genişletebilir. İki maske ve yeni bölgenin görsel uyumu kontrol edilir. Yaklaşık sınır çevresinde ek güvenlik payı uygulanır. İlk ve yeni güvenli analiz piksel sayıları arayüzde gösterilir.
- Yakın kadraj hizalaması, birbirine çok yakın görüntülerde katı şablon ve yüzey eşleşmesiyle maskelerin alana göre uyuşmadığı durumlarda küçük, güvenilir ortak bölgeyi inceleyebilir. Bu kısmi sonuçta maskenin dışındaki bölümler ve kenarlar değerlendirme dışında gösterilir.

## Uyarlamalı açı ve ortak yüzey karşılaştırması

Önce normal SIFT/RANSAC hizalaması denenir. Eşleşmeler yetmezse yerel kontrast düzeltmesi, daha düşük dokulu alanlara uyarlanmış SIFT ve daha geniş ölçek/açı aralığında nesne sınırı hizalaması denenir. Düz yüzeylerde dört köşe ile perspektif düzeltmesi uygulanabilir. Yeni hizalamalar ortak maske, eşleşme dağılımı ve görüntü uyumu kontrollerinden geçer. Kısmi çekimlerde kenar kaybı değerlendirme dışı bırakılır; güvenilir ortak yüzey incelenir.

Nesne sınırı bulunamadığında ve iki çekimde de ürün yüzeyi kadrajı dolduruyorsa **Yakın yüzeyi karşılaştır** seçeneği kullanılabilir. Bu seçenek yalnız yeterli ve dağılmış yüzey eşleşmeleri bulunursa sonuç verir. Farklı görünüm veya yetersiz ortak yüzey durumunda değerlendirme belirsiz kalabilir.

`evaluation/results/view-alignment-metrics.json` 56 kontrollü denemeyi içerir. 35 sentetik ürün dönüşümü, 20 gerçek ürün fotoğrafına uygulanan iki boyutlu açı/ölçek/perspektif dönüşümü ve bağımsız bir gerçek kamera çifti kullanıldı. Doğru değişim-yok sonucu 34'ten 47'ye yükseldi, yanlış hasar 7'den 0'a düştü, belirsiz sonuç 15'ten 9'a düştü. Tam kadraj klavyesinde isteğe bağlı yakın yüzey modu beş dönüşümü doğru değerlendirdi ve farklı ürün çiftini reddetti. Bunlar gerçek üç boyutlu kamera açıları için genel doğruluk oranı değildir.

```powershell
py -3 -m evaluation.evaluate_views --output view-results.json
py -3 -m unittest discover -v
```

## Süre ve zemin

- Sürenin çoğu GrabCut ile eşyayı zeminden ayırmada geçer. Bu iş her fotoğrafta bir kez yapılır (sonucu ürün adı için de kullanılır) ve yüzler aynı anda işlenir. Altı yüzlük gerçek bir gönderide süre 122 saniyeden 28 saniyeye indi, hasar sonuçları aynı kaldı. Süre bilgisayara ve fotoğrafa göre değişir.
- `product_outline.py` renkle bulunan sınırı öğrenilmiş yüzey parçalarıyla denetler. Beyaz gövdeli, siyah panelli bir ürün siyah zeminde panelinden kesilirse parçalar ürünü bütün görür ve sınır tamamlanır. Tamamlanan sınırla hizalama tutmazsa eski sınırla yeniden denenir.
- `Yeni iz veya eklenen parça` adı, haritanın yeni bir şey gördüğü ama bunun leke, eklenen parça veya ezik olduğunun ayırt edilemediği bölgeler içindir.
- `weak_border_share` eşya sınırının iki yanındaki renk farkını ölçer. Sınırın %12'sinden fazlası zeminden ayrılmıyorsa uygulama farklı renkte zemin ister. Yalnız bu durumda, zemine benzeyen parçalardaki işaretler hasar sayılmaz; kenar kaybı bu kuralın dışındadır.

## Yapısal bulgular

- Fotoğraf ve video karşılaştırmasında güçlü renk/parlaklık değişimi ile yeni düz kenarlar birlikte görüldüğünde, banknot veya kâğıt benzeri dikdörtgen ek malzeme olası örtülme olarak işaretlenir. Örtülen bölüm yapısal analizden çıkarılır, açık yüzeydeki adaylar değerlendirilir.
- Geniş yüzey bozulmaları, çok ölçekli ince çizikler ve kenar kaybı ayrı sinyallerden çıkarılır. Kenar kaybında maske değişiminin yanı sıra asıl fotoğraflarda görülebilen yerel bir değişim aranır.
- **Yakın planda incele** menüsü bulguyu seçerek iki hizalanmış görüntüde aynı bölgeyi büyütür. Piksel boyutu yaklaşık görüntü ölçüsüdür.
- Web kontrolünde MVTec AD'nin Defect Spectrum kopyasından şişe, metal somun ve vida görüntüleri kullanıldı. Aynı görüntünün açı/ışık dönüşümlerinde beş örnekte sıfır yeni bulgu, vida fotoğrafına eklenen kontrollü ince çizikte bir bulgu gözlendi. Üç ayrı örnek eşleştirmesi belirsiz çıktı. Tam çekim süresini veya genel doğruluğu ölçmez.
- [MVTec AD veri seti ve ticari olmayan kullanım koşulları](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) · [Defect Spectrum](https://huggingface.co/datasets/DefectSpectrum/Defect_Spectrum) · [OpenCV morfoloji](https://docs.opencv.org/4.x/d9/d61/tutorial_py_morphological_ops.html)

## Sonuç nasıl yorumlanır?

Eşyanın bütün karelerde aynı olup olmadığı görsel incelemeyle değerlendirilir. Kamera görüntüsündeki bir ekran, sanal kamera veya fiziksel sahne değişimi bu prototiple kesin ayırt edilemez. Sunucu zamanı, fotoğrafın oturuma kabul zamanıdır. İmza, aynı sunucunun oluşturduğu kayıt ile dosyaların sonradan uyuşup uyuşmadığını gösterir. Raporu doğrulamak için aynı kurulumdaki **Rapor doğrula** ekranı kullanılır. `.private/evidence.sqlite3` ilk paket hazırlanırken oluşturulur. Anahtar dosyasını paylaşma. Kaybedildiğinde önceki paketler bu kurulumda doğrulanamaz.

Yüzde, fiziksel hasarın boyutunu veya güven olasılığını göstermez. İşaretlenen piksellerin incelenen ortak maske içindeki oranıdır. Güçlü yansıma, düşük doku, başka bir yüz veya önemli 3B açı değişimi değerlendirmeyi zayıflatabilir. Kulaklık gibi parçaları dönen veya elde tutulan eşyada hasar yokken de işaret çıkabilir. Orijinal çekimler karşılaştırma maskesinin dışında kalan alanları incelemek için kullanılabilir. Prototip, proje çekimleri ve sentetik örneklerle kontrol edildi. Bu denemeler genel bir doğruluk oranı vermez.

## Sentetik demo

Bu iki görsel programla üretildi. İlk kare sağlam bir yüzeyi, ikinci kareye eklenen çizgi ise kontrollü bir yapısal değişimi temsil eder.

| Önce | Sonra |
| --- | --- |
| ![Çizgisiz sentetik yüzey](examples/demo-once.png) | ![Sentetik çizik eklenmiş yüzey](examples/demo-sonra.png) |

**Deneme çekimi** ekranında önce fotoğrafının kaynağı olarak **Fotoğraf yükle** seç ve `examples/demo-once.png` dosyasını aç. **Sonra çekimine geç** düğmesine bas. Sonra fotoğrafı olarak `examples/demo-sonra.png` dosyasını yükle ve **Ortak alanı analiz et** düğmesine bas. Beklenen bulgu **İnce çizik veya çatlak adayı**.

## Resimli proje tanıtımı

[Proje tanıtımı ve örnek analizler (PDF)](docs/Esya-Durum-Denetimi-Tanitim.pdf)

