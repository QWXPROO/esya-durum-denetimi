"""Mobile evidence capture and before/after surface inspection."""

from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
from urllib.parse import urlsplit
from uuid import uuid4
import sqlite3

import cv2
import numpy as np
from PIL import Image
import streamlit as st

import evidence
from product_recognition import PROFILES, agree_on_product, finding_zones, recognize_video_product
from video_analysis import MAX_VIDEO_MB, VIDEO_EXTENSIONS, review_videos, sample_video
from vision import OVERLAY_KIND, RetakeRequired, compare_photos, decode_photo


def start_record(item: str, stage: str) -> None:
    st.session_state.record = {
        "flow_version": 3,
        "id": uuid4().hex,
        "item": item,
        "stage": stage,
        "shots": [],
        "revision": 0,
        "package": None,
        "taking_photo": True,
    }


def capture_evidence() -> None:
    st.subheader("Kamera ile kanıt oluştur")
    record = st.session_state.get("record")
    if record is not None and record.get("flow_version") != 3:
        record["shots"] = [
            evidence.Shot(shot.view, shot.accepted_at, shot.jpeg)
            for shot in record["shots"] if shot.view in evidence.CAPTURE_VIEWS
        ]
        record.pop("challenge", None)
        record["flow_version"] = 3
        record["revision"] += 1
        if not record["shots"] and record["package"] is None:
            record["taking_photo"] = True
    if record is None:
        with st.form("create_record"):
            item = st.text_input("Eşya adı veya ilan referansı", max_chars=80)
            stage = st.selectbox("Çekim aşaması", evidence.STAGES)
            submitted = st.form_submit_button("Çekim oturumunu başlat", type="primary")
        if submitted:
            if item.strip():
                start_record(item.strip(), stage)
                st.rerun()
            st.warning("Eşya adını veya ilan referansını yaz.")
        return

    st.text(record["item"])
    shots = record["shots"]
    st.caption(f'{record["stage"]} · {len(shots)} / {evidence.MAX_SHOTS} çekim')
    if record["taking_photo"]:
        capture_shot(record)
        if (shots or record["package"] is not None) and st.button("Pakete dön", key="cancel_shot", type="tertiary"):
            record["taking_photo"] = False
            st.rerun()
    else:
        show_package_controls(record)
        if len(shots) < evidence.MAX_SHOTS and st.button("Başka açı çek", key="add_angle"):
            record["revision"] += 1
            record["taking_photo"] = True
            st.rerun()
    if st.button("Yeni oturum", key="restart_record", type="tertiary"):
        del st.session_state.record
        st.rerun()


def capture_shot(record: dict) -> None:
    st.markdown("#### Eşya fotoğrafı")
    st.caption("Bir görünüm seçip eşyanın o yüzünü net çek.")
    revision = f'{record["id"]}_{record["revision"]}'
    used_views = {shot.view for shot in record["shots"]}
    view = st.selectbox("Çekilen görünüm", [view for view in evidence.CAPTURE_VIEWS if view not in used_views],
                        key=f"detail_view_{revision}")
    photo = st.camera_input("Eşyayı seçtiğin açıdan çek", key=f"record_camera_{revision}")
    if not st.button("Fotoğrafı kaydet", key="accept_shot", type="primary",
                     disabled=photo is None, width="stretch"):
        return
    raw = photo.getvalue()
    if any(shot.jpeg == raw for shot in record["shots"]):
        st.warning("Bu çekim oturumda zaten var. Yeni bir fotoğraf çek.")
        return
    try:
        decode_photo(raw)
    except ValueError as error:
        st.warning(str(error))
        return
    record["shots"].append(evidence.Shot(view, evidence.now(), raw))
    record["package"] = None
    record["taking_photo"] = False
    st.rerun()


def show_package_controls(record: dict) -> None:
    with st.expander("Kaydedilen çekimleri gör"):
        for shot in record["shots"]:
            st.image(shot.jpeg, caption=shot.view, alt=f"{shot.view} için oturuma eklenen kamera çekimi")
    if record["package"] is None and st.button("Kanıt paketini hazırla", key="make_package", type="primary", width="stretch"):
        try:
            record["package"] = evidence.make_package(
                record["id"], record["item"], record["stage"], record["shots"]
            )
        except (OSError, sqlite3.Error, ValueError):
            st.error("Sunucu imzalı paketi hazırlayamadı. Yönetici, kayıt klasörüne erişimi kontrol etmeli.")
    if record["package"] is not None:
        st.download_button(
            "Kanıt paketini indir", record["package"],
            file_name=f'kanit-{record["id"][:12]}.zip', mime="application/zip",
            key="download_record", on_click="ignore", type="primary", width="stretch",
        )


def verified_upload(side: str, revision: int = 0):
    state_key = f"verified_{side}"
    uploaded = st.file_uploader("İmzalı kanıt paketi", type=["zip"], key=f"upload_{side}_{revision}",
                               max_upload_size=evidence.MAX_PACKAGE_BYTES // (1024 * 1024))
    if uploaded is None:
        st.session_state.pop(state_key, None)
        return None
    if uploaded.size > evidence.MAX_PACKAGE_BYTES:
        st.warning("Kanıt paketi 50 MB sınırını aşıyor.")
        return None

    raw = uploaded.getvalue()
    digest = sha256(raw).digest()
    cached = st.session_state.get(state_key)
    if cached is None or cached[0] != digest:
        st.session_state.pop(state_key, None)
        try:
            package = evidence.read_package(raw)
        except ValueError as error:
            st.warning(str(error))
            return None
        except (OSError, sqlite3.Error):
            st.error("Sunucu paketi doğrulayamadı. Yönetici, imzalama anahtarını kontrol etmeli.")
            return None
        cached = (digest, package)
        st.session_state[state_key] = cached
    package = cached[1]
    st.success("Paketin imzası ve fotoğraf özetleri doğrulandı.")
    st.text(package.item)
    st.caption(f"{package.stage} · {len(package.photos)} çekim")
    return package


def select_photo(label: str, side: str, revision: int):
    source = st.segmented_control(
        f"{label} fotoğrafının kaynağı", ("Kamera", "Fotoğraf yükle", "İmzalı kanıt paketi"),
        default="Kamera", required=True, key=f"source_{side}_{revision}",
    )
    if source == "Kamera":
        photo = st.camera_input(f"{label} fotoğrafını çek", key=f"camera_{side}_{revision}")
        return (photo.getvalue(), None) if photo is not None else (None, None)
    if source == "Fotoğraf yükle":
        photo = st.file_uploader(f"{label} fotoğrafını yükle", type=("jpg", "jpeg", "png"),
                                 key=f"photo_upload_{side}_{revision}",
                                 max_upload_size=evidence.MAX_PHOTO_BYTES // (1024 * 1024))
        return (photo.getvalue(), None) if photo is not None else (None, None)
    package = verified_upload(side, revision)
    if package is None:
        return None, None
    view = st.selectbox(
        "Paketten görünüm seç", [view for view in package.photos if view != evidence.CODE_VIEW],
        key=f"photo_{side}_{revision}_{package.inspection_id}",
    )
    return package.photos[view].jpeg, view


def decode_comparison_input(raw: bytes) -> np.ndarray:
    if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return decode_photo(raw)
    if len(raw) > evidence.MAX_PHOTO_BYTES:
        raise ValueError("En fazla 8 MB boyutunda bir PNG yükle.")
    try:
        with Image.open(BytesIO(raw), formats=["PNG"]) as image:
            width, height = image.size
            if min(width, height) < 100 or width * height > 20_000_000:
                raise ValueError("Fotoğrafın kısa kenarı en az 100 piksel, toplam alanı en fazla 20 megapiksel olmalı.")
            return cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    except (OSError, Image.DecompressionBombError, cv2.error) as error:
        raise ValueError("PNG okunamadı. Farklı bir fotoğraf yükle.") from error


def reset_comparison(*, keep_before: bool = False) -> None:
    st.session_state.comparison_revision += 1
    st.session_state.pop("comparison", None)
    st.session_state.pop("retake_side", None)
    st.session_state.pop("comparison_inputs", None)
    st.session_state.pop("comparison_closeup", None)
    st.session_state.pop("verified_after", None)
    if not keep_before:
        st.session_state.pop("before_photo", None)
        st.session_state.pop("verified_before", None)


def compare() -> None:
    st.subheader("Önce / sonra karşılaştır")
    revision = st.session_state.setdefault("comparison_revision", 0)
    before_photo = st.session_state.get("before_photo")
    if before_photo is None:
        st.markdown("#### 1. Önce fotoğrafı")
        st.caption("Nesneyi düz zeminde ortala ve inceleyeceğin yüzü çek.")
        raw, view = select_photo("Önce", "before", revision)
        if st.button("Sonra çekimine geç", key="keep_before", type="primary",
                     width="stretch", disabled=raw is None):
            try:
                decode_comparison_input(raw)
            except ValueError as error:
                st.warning(str(error))
                return
            st.session_state.before_photo = raw, view
            st.rerun()
        return

    before, before_view = before_photo
    saved = st.session_state.get("comparison")
    if saved is None:
        st.markdown("#### 2. Sonra fotoğrafı")
        st.caption("Aynı yüzü benzer ışık, açı ve uzaklıkta çek.")
        with st.expander("Önce fotoğrafına bak"):
            st.image(before, alt="Hizalama için kullanılacak önce çekimi")
        after, after_view = select_photo("Sonra", "after", revision)
        same_view = before_view is None or after_view is None or before_view == after_view
        if not same_view:
            st.warning("İki paketten aynı görünümü seç.")
        if st.button("Ortak alanı analiz et", type="primary", width="stretch",
                     key="compare_pair", disabled=after is None or not same_view):
            analyze_pair(before, after)
            st.rerun()
    else:
        result, issue = saved
        if issue:
            show_inconclusive(issue, st.session_state.comparison_inputs)
            if issue["code"] in ("foreground", "alignment") and not st.session_state.get("comparison_closeup"):
                st.caption("İki çekimde de kadrajı ürün yüzeyi dolduruyorsa yakın yüzey incelemesini kullanabilirsin.")
                if st.button("Yakın yüzeyi karşılaştır", key="compare_closeup"):
                    analyze_pair(*st.session_state.comparison_inputs, closeup=True)
                    st.rerun()
        else:
            show_comparison(result)
            with st.expander("Orijinal karşılaştırma fotoğrafları"):
                for label, raw in zip(("Önce", "Sonra"), st.session_state.comparison_inputs):
                    st.image(raw, caption=label)
        if st.button("Aynı çekimleri yeniden analiz et", key="reanalyze_pair"):
            analyze_pair(*st.session_state.comparison_inputs, closeup=st.session_state.get("comparison_closeup", False))
            st.rerun()
        retry_before = st.session_state.get("retake_side") == "before"
        label = "Önce fotoğrafını değiştir" if retry_before else "Sonra fotoğrafını değiştir"
        if st.button(label, key="retake_after"):
            reset_comparison(keep_before=not retry_before)
            st.rerun()

    if st.button("Yeni karşılaştırma", key="reset_comparison", type="tertiary"):
        reset_comparison()
        st.rerun()


def analyze_pair(before, after, *, closeup=False) -> None:
    st.session_state.comparison_inputs = (before, after)
    st.session_state.comparison_closeup = closeup
    try:
        with st.spinner("Ortak alan analiz ediliyor…"):
            if before == after:
                raise RetakeRequired("İki dosya aynı çekime ait.", code="duplicate_photo")
            inputs = []
            for side, raw in (("before", before), ("after", after)):
                try:
                    inputs.append(decode_comparison_input(raw))
                except ValueError as error:
                    raise RetakeRequired(str(error), side=side, code="invalid_photo") from error
            result = compare_photos(*inputs, closeup=closeup)
            product = agree_on_product(*inputs)
            if product:
                result.diagnostics["product"] = asdict(product)
                result.diagnostics["product_zones"] = finding_zones(result.before_view, result.findings, product.name)
        st.session_state.comparison = (result, None)
    except (ValueError, cv2.error) as error:
        message = "Görüntü işlenemedi. İki çekimin de netliğini kontrol et." if isinstance(error, cv2.error) else str(error)
        structured = isinstance(error, RetakeRequired)
        issue = {
            "code": error.code if structured else "processing_error",
            "message": message,
            "suggested_photo": error.side if structured else None,
            "diagnostics": error.diagnostics if structured else {},
        }
        st.session_state.comparison = (None, issue)
        st.session_state.retake_side = issue["suggested_photo"]


def show_inconclusive(issue, photos) -> None:
    st.warning(issue["message"], title="Otomatik sonuç belirsiz")
    st.caption("İstersen fotoğraflardan birini değiştir.")
    if issue["code"] != "invalid_photo":
        with st.expander("Önce ve sonra fotoğraflarını incele"):
            for label, photo in zip(("Önce", "Sonra"), photos):
                st.image(photo, caption=label, alt=f"Elle inceleme için {label.lower()} fotoğrafı")


def show_comparison(result, *, profile=None, ui_key="photo") -> None:
    prediction = result.diagnostics.get("product")
    if profile is None:
        profile = show_product(prediction, ui_key)
    filtered = result.diagnostics.get("local_shift_filtered_regions", 0)
    if filtered:
        st.info(f"{filtered} bölgede mevcut desenin açıyla yer değiştirdiği görüldü.")
    if result.diagnostics.get("clipped_edge_pixels_excluded"):
        st.caption("Kadraj dışında kalan kenar pikselleri hasar değerlendirmesine alınmadı.")
    if result.diagnostics.get("closeup_surface_only"):
        st.warning("Yakın çekimde yalnızca güvenilir özellik eşleşmelerinin çevresindeki ortak yüzey incelendi. "
                   "Nesne dış sınırı ve diğer yüzeyler değerlendirilmedi.")
    elif result.diagnostics.get("refined_common_pixels"):
        st.warning("Nesne sınırları her iki görüntüde yeniden çıkarıldı. Güvenilir ortak iç yüzey genişletildi. "
                   "Sınırların kesinliği düşük olduğundan kenar kaybı değerlendirilmedi.")
    elif result.diagnostics.get("mask_disagreement_recovered"):
        st.warning("Nesne sınırları iki çekimde farklı bulundu. Eşleşen güvenilir yüzey incelendi. "
                   "Nesnenin diğer bölümleri ve kenarları için sonuç verilmedi.")
    elif result.limited:
        st.warning("Fotoğrafların yalnızca güvenle örtüşen bölümü incelendi. Nesne kenarları ve diğer bölgeler değerlendirme dışında.")
    findings = getattr(result, "findings", ())
    overlays = sum(finding.kind == OVERLAY_KIND for finding in findings)
    structural = result.region_count - overlays
    uncertain = result.diagnostics.get("uncertain_surface_regions", 0)
    if uncertain:
        st.warning(f"{uncertain} bölgede açı ve yüzey değişimi güvenle ayırt edilemedi. Bu alanlar için kesin sonuç verilmedi.")
    if overlays:
        st.warning(f"{overlays} olası örtülme veya ek malzeme bölgesi. Turkuaz alanın altında kalan yüzey değerlendirilemedi.")
        if not structural and not result.diagnostics.get("unconfirmed_video_regions") and not uncertain:
            if result.diagnostics.get("open_surface_too_small"):
                st.info("Kalan açık yüzey yapısal değerlendirme için yetersiz.")
            else:
                st.info("İncelenen açık yüzeyde belirgin yapısal değişim adayı bulunmadı.")
    if structural:
        st.warning(f"{structural} olası yapısal değişim bölgesi işaretlendi. İşaretleri asıl çekimlerle incele.")
        st.caption("Turuncu işaretler yüzeydeki veya kenardaki olası yapısal değişimleri gösterir.")
    elif not overlays and not result.diagnostics.get("unconfirmed_video_regions") and not uncertain:
        st.info("İncelenen bölgelerde belirgin yapısal değişim adayı bulunmadı.")
    st.image(
        result.marked_view, channels="BGR", caption="Yüzey ve kenar incelemesi",
        alt=f"Nesnede işaretlenen {result.region_count} inceleme bulgusu.",
    )
    if findings:
        learned_types = sorted({finding.learned_kind for finding in findings if finding.learned_kind is not None})
        if learned_types:
            st.caption("Öğrenilen hasar türü önerileri: " + ", ".join(learned_types))
        zones = finding_zones(result.before_view, findings, profile)
        labels = ["Bulgu seç"] + [
            f"{i}. {finding.kind} adayı" + (f" · {zones[i - 1]['zone']}" if profile in PROFILES and i <= len(zones) else "")
            for i, finding in enumerate(findings, 1)
        ]
        selected = st.selectbox("Yakın planda incele", labels, key=f"finding_{ui_key}")
        if selected != labels[0]:
            finding = findings[labels.index(selected) - 1]
            x, y, w, h = finding.box
            pad = max(18, round(0.35 * max(w, h)))
            crop = np.s_[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
            left, right = st.columns(2)
            left.image(result.before_view[crop], channels="BGR", caption="Önce", alt="Seçilen bölgenin önceki görüntüsü")
            right.image(result.marked_view[crop], channels="BGR", caption="Sonra", alt="Seçilen bölgenin işaretli görüntüsü")
            st.caption(f"İşaretin görüntüdeki en uzun boyutu yaklaşık {finding.extent_px} piksel.")
            if finding.learned_kind is not None:
                st.info(f"Öğrenilen hasar türü önerisi: {finding.learned_kind}. "
                        f"Model skoru {finding.learned_score:.2f}.")
    with st.expander("Hizalama ayrıntıları"):
        st.caption(f"{result.alignment} · Ortak görünüm %{result.coverage * 100:.1f}")
        if result.diagnostics.get("refined_common_pixels"):
            details = result.diagnostics
            st.caption(f"İlk ortak maske %{100 * details['initial_common_coverage']:.1f}. "
                       f"Güvenli analiz alanı {details['initial_analysis_pixels']:,} → "
                       f"{details['refined_analysis_pixels']:,} piksel.")
        st.image(result.common_view, channels="BGR", alt="İki çekimin karşılaştırıldığı ortak nesne yüzeyi")


def show_product(prediction, ui_key: str) -> str:
    profile = prediction["name"] if prediction else "Genel ürün"
    if prediction:
        st.caption(f"Önerilen ürün türü · {profile}")
    with st.expander("Ürün türü ve kontrol noktaları"):
        options = ("Genel ürün", *PROFILES)
        profile = st.selectbox("Ürün türü", options, index=options.index(profile), key=f"profile_{ui_key}_{profile}")
        if profile in PROFILES:
            st.write(PROFILES[profile])
        else:
            st.write("Gövdeyi, köşeleri ve bağlantı noktalarını farklı açılardan gözden geçir.")
    return profile


def video_input(label: str, key: str):
    return st.file_uploader(
        label, type=VIDEO_EXTENSIONS, key=f"video_capture_{key}", max_upload_size=MAX_VIDEO_MB,
        help="Her aşama için kısa bir video dosyası yükle.",
    )


def examine_videos(first, second, key: str) -> None:
    if first is None or second is None:
        return
    identity = tuple(sha256(clip[0]).digest() for clip in (first, second))
    state_key = f"video_review_{key}"
    if st.button("Videoları incele", key=f"video_analyze_{key}", type="primary", width="stretch"):
        with st.spinner("Net kareler seçiliyor ve benzer yüzler eşleştiriliyor…"):
            try:
                if identity[0] == identity[1]:
                    raise ValueError("İki dosya aynı videoya ait.")
                review = review_videos(sample_video(*first), sample_video(*second))
                product = recognize_video_product(review.before_frames, review.after_frames)
                st.session_state[state_key] = (identity, review, asdict(product) if product else None, None)
            except (ValueError, cv2.error) as error:
                message = str(error) if isinstance(error, ValueError) else "Video işlenemedi. Kısa bir MP4 çekimini dene."
                st.session_state[state_key] = (identity, None, None, message)
    saved = st.session_state.get(state_key)
    if saved is None or saved[0] != identity:
        return
    _, review, prediction, message = saved
    if message:
        st.warning(message)
        return
    profile = show_product(prediction, f"video_{key}")
    excluded_frames = getattr(review, "excluded_frames", [])
    if excluded_frames:
        st.caption(f"Kadraj kenarına çok yakın {len(excluded_frames)} kare değerlendirme dışında.")
    if not review.views:
        if review.attempted_pairs == 0 and excluded_frames:
            st.warning("Ürünün tamamının kadrajda olduğu kareler gerekiyor.")
        else:
            st.warning("İki videoda güvenilir biçimde eşleşen görünüm bulunamadı.")
        with st.expander("Örnek kareleri incele"):
            for column, label, frames in zip(
                st.columns(2), ("Önce", "Sonra"), (review.before_frames, review.after_frames),
            ):
                frame = max(frames, key=lambda item: item.sharpness)
                column.image(frame.image, channels="BGR", caption=label,
                             alt=f"{label} videosundan seçilen en net örnek kare.")
    else:
        st.caption(f"{len(review.views)} kare çifti incelendi. Görüntüde kapalı kalan yüzler değerlendirilemez.")
        labels = [f"{i}. Kare çifti · {view.before.second:.1f} sn / {view.after.second:.1f} sn"
                  for i, view in enumerate(review.views, 1)]
        selected = st.selectbox("İncelenen kare çifti", labels, key=f"video_view_{key}")
        index = labels.index(selected)
        view = review.views[index]
        unconfirmed = getattr(view, "unconfirmed", ())
        if unconfirmed:
            st.caption("Örtülme veya açı farkından güvenle ayrılamayan değişimler değerlendirme dışında.")
        show_comparison(view.result, profile=profile, ui_key=f"video_{key}_{index}")
        with st.expander("Kırpılmamış kareleri gör"):
            left, right = st.columns(2)
            left.image(view.before.image, channels="BGR", caption="Önce",
                       alt="Önce videosundan seçilen karede ürünün görünen tamamı")
            right.image(view.after.image, channels="BGR", caption="Sonra",
                        alt="Sonra videosundan seçilen karede ürün ve görünen örtü")


def video_page() -> None:
    st.subheader("Video ile önce / sonra")
    st.caption("Her aşama için 6–12 saniye çek. Ürünü yavaşça çevir, bağlantı noktalarında bir an dur.")
    before = video_input("Önce videosu", "standalone_before")
    after = video_input("Sonra videosu", "standalone_after")
    examine_videos(
        (before.getvalue(), before.name) if before is not None else None,
        (after.getvalue(), after.name) if after is not None else None,
        "standalone",
    )


def show_camera_access_hint() -> None:
    address = urlsplit(st.context.url or "")
    if address.scheme == "http" and address.hostname not in {"localhost", "127.0.0.1", "::1"}:
        st.warning("Telefon kamerası için uygulamanın HTTPS adresini Chrome veya Safari'de aç.")


st.set_page_config(page_title="Eşya Durum Denetimi", layout="centered")
# The interface already uses Turkish. Prevent page translators from moving
# React-owned text nodes when the camera switches to its captured preview.
st.html(
    """<script>
    document.documentElement.lang = "tr";
    document.documentElement.translate = false;
    document.documentElement.classList.add("notranslate");
    if (!document.querySelector('meta[name="google"][content="notranslate"]')) {
        const hint = document.createElement("meta");
        hint.name = "google";
        hint.content = "notranslate";
        document.head.appendChild(hint);
    }
    </script>""",
    unsafe_allow_javascript=True,
)
st.title("Eşya Durum Denetimi")
mode = st.radio("İşlem", ("Kanıt oluştur", "Önce / sonra karşılaştır", "Video ile incele", "Kanıt doğrula"), horizontal=True)
if mode == "Kanıt oluştur":
    show_camera_access_hint()
    capture_evidence()
elif mode == "Önce / sonra karşılaştır":
    show_camera_access_hint()
    compare()
elif mode == "Video ile incele":
    show_camera_access_hint()
    video_page()
else:
    st.subheader("Kanıt paketini doğrula")
    st.caption("Bu sunucunun imzaladığı ZIP paketinin kayıt ve fotoğraf bütünlüğünü kontrol et.")
    package = verified_upload("check")
    if package is not None:
        for view, photo in package.photos.items():
            with st.expander(view):
                st.caption(f"Sunucunun kayıt zamanı (UTC) {photo.accepted_at}")
                if photo.recognized_code is not None:
                    st.caption(f"Genel çekimde doğrulanan kod {photo.recognized_code}")
                elif photo.challenge is not None:
                    st.caption(f"Fotoğrafta elle kontrol edilecek kod {photo.challenge}")
                st.image(photo.jpeg, alt=f"{view} için imzalı fotoğraf")
