# Model ve veri kaynakları

- `dinov2-small.onnx`: [DINOv2-small](https://huggingface.co/facebook/dinov2-small), Meta AI, Apache-2.0 (`LICENSE-DINOV2.txt`). ONNX dosyası onnx-community sürümünden alındı; bu projede yarım duyarlığa çevrildi ve ara katman çıktıları eklendi.
- `dinov2-heads.npz`: DINOv2'nin son normalleştirme değerleri ve bu projede eğitilen ürün adı katmanı. Eğitimin başlangıcında [ImageNet sınıflandırma katmanı](https://huggingface.co/facebook/dinov2-small-imagenet1k-1-layer) (Apache-2.0) kullanıldı.
- Ürün adı katmanının eğitim fotoğrafları: [Open Images V7](https://storage.googleapis.com/openimages/web/index.html) (etiketler CC BY 4.0, fotoğraflar CC BY 2.0 olarak listelenmiştir) ve [Caltech-256](https://data.caltech.edu/records/nyy15-4j048) (CC BY 4.0). Fotoğraflar bu depoda dağıtılmaz.
- `cover-model.npz`, `damage-model.npz`: bu projede sentetik görüntülerle eğitildi.
- RAD veri seti yalnız yerel ölçümde kullanıldı; eğitimde kullanılmadı ve dağıtılmaz.
