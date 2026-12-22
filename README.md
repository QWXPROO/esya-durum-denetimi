# Eşya Durum Denetimi

Görüntü İşleme dersi için Python, OpenCV ve Streamlit prototipi. Gönderim ve teslim sırasında fotoğraflı kanıt kaydı oluşturur. Karşılaştırmayı aynı ürün yüzeyinin iki çekimde örtüşen bölümüne sınırlar.

## Geliştirme dalı: öğrenilen örtülme sınıflandırması

Bu dal, önce/sonra görüntülerinin ortak alanındaki değişim adaylarını ikinci bir yöntemle değerlendirir. OpenCV renk farkı, kontur, kenar ve doku özelliklerinden 16 sayısal değer çıkarır. NumPy ile eğitilen 16 girişli, 24 gizli nöronlu ve tek çıkışlı bir sinir ağı, bölgenin ek malzeme/örtülme olma olasılığına ilişkin bir skor üretir. Yüksek model skoru ve ayrıca yeterli görsel kanıt gerektiğinde örtülmüş alan yapısal analizden çıkarılır. Dikdörtgen örtüler için mevcut kural tabanlı yöntem korunur. Model dosyası bulunmadığında uygulama mevcut kurallarla çalışır.

Eğitim ve değerlendirme:

```powershell
py -3 -m training.train_cover_model
py -3 -m evaluation.evaluate_cover_model
py -3 -m unittest -v tests.test_inspection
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
py -3 -m unittest -v tests.test_inspection
```

- Eğitimde 762 etiketli sentetik bölge (gerçek çıkışa benzetilmiş OpenCV adayları dahil) kullanıldı. Eğitimden ayrı klavye, kulaklık ve kâğıt biçimlerinde 292 adayın 280'i doğru sınıflandırıldı, 4'ü yanlış sınıflandırıldı, 8'inde model eşiği sağlanmadı. `evaluation/results/damage-model-metrics.json` ayrıntılı sınıf matrisi ve yeni ezilme eşiği kontrolünü içerir.
- Fotoğraf akışında 32 kontrollü senaryoda doğru hasar-var/yok sonucu 26'dan 29'a, beklenen hasar türünün bulunması 23 hasarlı senaryoda 10'dan 20'ye çıktı. `evaluation/results/damage-pipeline-metrics.json` her denemeyi içerir. Burada önceki örtülme modeli her iki sürümde de açıktır. Şişe, metal somun ve vida gerçek fotoğraflarına yapay çizik, gölgeleme ve kenar kaybı eklenmiş denemeler ile kullanıcı çekimlerinden bilinen peçete yırtığı ve değişmeyen cihaz örnekleri kullanıldı. Kaynak fotoğraflar depoya gönderilmedi.
- Metal somunda zayıf ezilme ve vidada küçük kenar kaybı kaçırılabilir. Tam kadrajı kaplayan klavye fotoğrafında nesne ayrımı belirsiz kalmıştır. Sentetik hasar ve görüntüdeki gölgeleme gerçek fiziksel ezilme derinliğini ölçmez. Model skoru kalibre edilmiş doğruluk olasılığı değildir. Gerçek ürünlerin etiketlenmiş çok sayıda önce/sonra çekimiyle daha kapsamlı doğrulama gerekir.

## Proje klasörleri

- Kök klasörde uygulama ve görüntü işleme modülleri bulunur. Streamlit giriş noktası `app.py` dosyasıdır.
- `models/` yalnız eğitilmiş model ağırlıklarını ve model lisansını içerir.
- `training/` iki modelin tekrar üretilebilen eğitim kodlarını içerir.
- `evaluation/` değerlendirme kodları, `evaluation/results/` ise test ölçümleridir.
- `tests/` otomatik testler, `examples/` sentetik fotoğraf çifti ve `docs/` resimli proje tanıtımı için kullanılır.

## Windows ve VS Code

Proje klasörünü VS Code'da aç. İlk kurulum ve çalıştırma için terminalde şunları çalıştır:

```powershell
py -3 -m pip install -r requirements.txt
py -3 -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Sonraki başlatmalarda ikinci komut yeterli. Tarayıcıda [http://127.0.0.1:8501](http://127.0.0.1:8501) adresini aç. 8501 üzerinde aynı proje çalışıyorsa sayfayı yenile veya o işlemi aynı komutla yeniden başlat.

## Video ile inceleme

- **Video ile incele** ekranına önce ve sonra videolarını yükle, ardından **Videoları incele** düğmesine bas.
- Her klip için 6–12 saniye önerilir. Sınır 20 saniye ve 24 MB. MP4/H.264 en uyumlu seçenektir.
- Yazılım en çok dokuz örnek kare alır. Bulanık veya nesnesi kadraj kenarına çok yakın olan kareleri ayırır ve en fazla üç güvenilir kare çiftini gösterir.
- Video incelemesi olası örtülmeyi ayrı işaretler. Ana sonuç birden fazla kare çiftinde aynı bölgede doğrulanan sinyalleri gösterir. Turkuaz işaret olası örtülmeyi gösterir. Örtünün altında ve çekimde görünmeyen yüzeyler değerlendirme dışındadır. Örtülme görülen karelerdeki farklar, örtülme sinyali olmayan başka bir kare çiftiyle desteklenmedikçe hasar adayı olarak gösterilmez. Kırpılmamış kareler sonuç ekranında açılabilir.

## Ürün türü

MobileNetV2 laptopta çalışır ve desteklenen ürünler için tür önerir. Fare, klavye, telefon, kutu, şişe gibi profiller kontrol noktalarını ve bulguların yerleşimini gösterir. Ürün türü ve kontrol noktaları bölümünden profili değiştirebilirsin. Kulaklık ve peçete gibi ürünler elle de seçilebilir. Kaba görüntü bölgeleri bir parçanın kesin olarak görüldüğünü göstermez. Sağlamlık kararı için OpenCV'nin yapısal bulguları ve asıl görüntüler incelenir.

Model kaynağı [OpenCV Zoo MobileNetV2](https://huggingface.co/opencv/image_classification_mobilenet). Model lisansı `models/LICENSE-MOBILENET.txt` dosyasındadır. Paketlenen modelin SHA-256 özeti `c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5` değeridir. Web klavye kontrolü [Joe lope, Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Computer_keyboard.jpg), CC BY-SA 4.0. Bu fotoğraf dağıtım paketine eklenmedi.

## 3 dakikalık demo

1. **Kanıt oluştur.** Eşya veya ilan referansını yaz ve çekim aşamasını seç. Genel görünüm, Üst, Alt, Yan, Ön veya Arka seçeneklerinden birini seçip çek. Bir çekimle paket oluşturabilir, toplam altı farklı görünüm kaydedebilirsin.
2. **Kanıt doğrula.** ZIP’i aynı sunucuya yükleyip fotoğrafların bütünlüğünü, kayıt zamanlarını ve görünümleri incele.
3. **Önce / sonra karşılaştır.** Kamera ile çek, JPG/PNG yükle veya imzalı kanıt ZIP’inden bir görünüm seç. İki çekimde de aynı yüzü göster. Her fotoğraf en fazla 8 MB olabilir.
4. İşaretli sonucu ekranda incele. **Hizalama ayrıntıları** bölümünde karşılaştırılan ortak alanı görebilirsin.

## Dosyalar ve testler

- `app.py` mobil kullanıcı arayüzünü ve oturum akışını yürütür.
- `video_analysis.py` videoyu yerelde çözer ve eşleşen ürün karelerini seçer.
- `product_recognition.py` hazır modeli çalıştırır ve ürün profillerini içerir.
- `vision.py` GrabCut ile nesneyi ayırır. SIFT/RANSAC ile hizalar ve az dokulu yüzeylerde sınır hizalamasını dener. Yalnız ortak alanda yapısal değişim adayları üretir.
- `evidence.py` kamera JPEG'lerini işlenmeden saklayan ZIP, UTC kabul zamanları, SHA-256 fotoğraf özetleri ve HMAC-SHA256 kayıt doğrulaması üretir.
- `tests/test_inspection.py` yapay görüntü, paket bütünlüğü ve Streamlit regresyonlarını test eder.

```powershell
py -3 -m unittest -v tests.test_inspection
```

## Karşılaştırma sonucu

- Uygulama sırasıyla özellik tabanlı perspektif, daha kısıtlı özellik hizalaması ve nesne sınırına dayalı hizalamayı dener. Yeterli eşleşme varsa maske uyuşmazlığında yalnızca güvenilir ortak yüzeyi inceleyebilir. Kısmi sonuçta kenar kaybı değerlendirilmez.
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
py -3 -m unittest -v tests.test_inspection
```

## Yapısal bulgular

- Fotoğraf ve video karşılaştırmasında güçlü renk/parlaklık değişimi ile yeni düz kenarlar birlikte görüldüğünde, banknot veya kâğıt benzeri dikdörtgen ek malzeme olası örtülme olarak işaretlenir. Örtülen bölüm yapısal analizden çıkarılır, açık yüzeydeki adaylar değerlendirilir.
- Geniş yüzey bozulmaları, çok ölçekli ince çizikler ve kenar kaybı ayrı sinyallerden çıkarılır. Kenar kaybında maske değişiminin yanı sıra asıl fotoğraflarda görülebilen yerel bir değişim aranır.
- **Yakın planda incele** menüsü bulguyu seçerek iki hizalanmış görüntüde aynı bölgeyi büyütür. Piksel boyutu yaklaşık görüntü ölçüsüdür.
- Web kontrolünde MVTec AD'nin Defect Spectrum kopyasından şişe, metal somun ve vida görüntüleri kullanıldı. Aynı görüntünün açı/ışık dönüşümlerinde beş örnekte sıfır yeni bulgu, vida fotoğrafına eklenen kontrollü ince çizikte bir bulgu gözlendi. Üç ayrı örnek eşleştirmesi belirsiz çıktı. Tam çekim süresini veya genel doğruluğu ölçmez.
- [MVTec AD veri seti ve ticari olmayan kullanım koşulları](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) · [Defect Spectrum](https://huggingface.co/datasets/DefectSpectrum/Defect_Spectrum) · [OpenCV morfoloji](https://docs.opencv.org/4.x/d9/d61/tutorial_py_morphological_ops.html)

## Sonuç nasıl yorumlanır?

Eşyanın bütün karelerde aynı olup olmadığı görsel incelemeyle değerlendirilir. Kamera görüntüsündeki bir ekran, sanal kamera veya fiziksel sahne değişimi bu prototiple kesin ayırt edilemez. Sunucu zamanı, fotoğrafın oturuma kabul zamanıdır. İmza, aynı sunucunun oluşturduğu kayıt ile dosyaların sonradan uyuşup uyuşmadığını gösterir. Alıcı doğrulama için güvenilen aynı sunucuyu kullanır. `.private/evidence.sqlite3` ilk paket hazırlanırken oluşturulur. Anahtar dosyasını paylaşma. Kaybedildiğinde önceki paketler bu kurulumda doğrulanamaz.

Yüzde, fiziksel hasarın boyutunu veya güven olasılığını göstermez. İşaretlenen piksellerin incelenen ortak maske içindeki oranıdır. Güçlü yansıma, düşük doku, başka bir yüz veya önemli 3B açı değişimi değerlendirmeyi zayıflatabilir. Orijinal çekimler karşılaştırma maskesinin dışında kalan alanları incelemek için kullanılabilir. Prototip, proje çekimleri ve sentetik örneklerle kontrol edildi. Bu denemeler genel bir doğruluk oranı vermez.

## Sentetik demo

Bu iki görsel programla üretildi. İlk kare sağlam bir yüzeyi, ikinci kareye eklenen çizgi ise kontrollü bir yapısal değişimi temsil eder.

| Önce | Sonra |
| --- | --- |
| ![Çizgisiz sentetik yüzey](examples/demo-once.png) | ![Sentetik çizik eklenmiş yüzey](examples/demo-sonra.png) |

Önce fotoğrafının kaynağı olarak **Fotoğraf yükle** seç ve `examples/demo-once.png` dosyasını aç. **Sonra çekimine geç** düğmesine bas. Sonra fotoğrafı olarak `examples/demo-sonra.png` dosyasını yükle ve **Ortak alanı analiz et** düğmesine bas. Beklenen bulgu **İnce çizik veya çatlak adayı**.

## Resimli proje tanitimi

[Proje tanıtımı ve örnek analizler (PDF)](docs/Esya-Durum-Denetimi-Tanitim.pdf)

