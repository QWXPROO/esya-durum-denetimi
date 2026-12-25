"""Comparison screens: practice pair, video pair, file check and the shared result view."""

from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
from threading import Lock
from urllib.parse import urlsplit
import sqlite3

import cv2
import numpy as np
from PIL import Image
import streamlit as st

import evidence
import shipments
from change_map import VIEW_CHANGE, novelty_picture
from product_recognition import PROFILES, agree_on_product, finding_zones, recognize_video_product
from video_analysis import MAX_VIDEO_MB, VIDEO_EXTENSIONS, review_videos, sample_video
from shipments import CLEAN, DAMAGE, LOOK, MISSING, PARTIAL, RETAKE
from vision import MAX_UPLOAD_BYTES, OVERLAY_KIND, RetakeRequired, capture_problem, compare_photos, decode_photo, shrink_photo, trim_black_bars

CAMERA_RESOLUTION = "1080p"  # Without this, phones send a picture only as large as the preview.
ENOUGH_SHARED = .75  # Below this share of the product, "no change" would claim too much.
BADGES = {CLEAN: ("green", ":material/check_circle:"), PARTIAL: ("blue", ":material/incomplete_circle:"),
          LOOK: ("orange", ":material/visibility:"), DAMAGE: ("red", ":material/warning:"),
          RETAKE: ("gray", ":material/replay:"), MISSING: ("gray", ":material/no_photography:")}


@st.cache_data(max_entries=40, show_spinner=False)
def without_bars(raw: bytes) -> bytes:
    """Some cameras add black bars beside an upright picture. The stored original keeps them."""
    image = decode_comparison_input(raw)
    trimmed = trim_black_bars(image)
    return raw if trimmed.shape == image.shape else cv2.imencode(".jpg", trimmed)[1].tobytes()


@st.cache_data(max_entries=40, show_spinner="Çekim kontrol ediliyor…")
def shot_problem(raw: bytes, reference: bytes | None = None) -> str | None:
    """Advice for retaking a readable photo; an unreadable one raises ValueError."""
    image = trim_black_bars(decode_comparison_input(raw))
    if reference is not None:
        first = trim_black_bars(decode_comparison_input(reference))
        ratios = [picture.shape[1] / picture.shape[0] for picture in (first, image)]
        if min(ratios) < .95 and max(ratios) > 1.05:
            return f"İlk fotoğraf {'yatay' if ratios[0] > 1 else 'dikey'} çekilmiş. Telefonu aynı yönde tutup yeniden çek."
    return capture_problem(image)


def show_shot_check(raw: bytes, reference: bytes | None = None) -> str | None:
    problem = shot_problem(raw, reference)
    if problem:
        st.warning(problem)
    else:
        st.success("Çekim uygun.")
    return problem


def judge(result, issue) -> tuple[str, str]:
    """Reduce one comparison to the status and note written in the report."""
    if issue:
        return RETAKE, issue["message"]
    covers = sum(finding.kind == OVERLAY_KIND for finding in result.findings)
    damage = len(result.findings) - covers
    notes = []
    if damage:
        kinds = sorted({f.learned_kind or f.kind for f in result.findings if f.kind != OVERLAY_KIND})
        notes.append(f"{damage} bölge işaretlendi: {', '.join(kinds)}.")
    if covers:
        notes.append(f"{covers} bölge örtülmüş veya üzerine bir şey eklenmiş olabilir.")
    unsure = result.diagnostics.get("uncertain_surface_regions", 0)
    if unsure:
        notes.append(f"{unsure} bölgede açı farkı ile hasar ayırt edilemedi.")
    nearby = [] if result.findings else result.diagnostics.get("check_again_boxes", [])
    if nearby:
        notes.append(f"{len(nearby)} bölge önceki fotoğraftan biraz farklı.")
    similar = result.diagnostics.get("similar_background", False)
    if similar:
        notes.append("Eşya zeminle aynı renkte olduğu için bazı kısımları incelenmemiş olabilir.")
    if result.limited or result.coverage < ENOUGH_SHARED:
        notes.append(f"İki çekimde ortak görünen %{100 * result.coverage:.0f} bölüm incelendi"
                     + (", kenarlar değerlendirilmedi." if result.limited else "."))
    if damage:
        status = DAMAGE
    elif covers or unsure or nearby:
        status = LOOK
    else:
        status = PARTIAL if similar or result.coverage < ENOUGH_SHARED else CLEAN
    if status in (CLEAN, PARTIAL):
        notes.insert(0, "İncelenen yüzeyde belirgin bir fark görülmedi.")
    return status, " ".join(notes)


def show_status(status: str) -> None:
    color, icon = BADGES[status]
    st.badge(status, color=color, icon=icon)


def select_photo(label: str, side: str, revision: int) -> bytes | None:
    source = st.segmented_control(
        f"{label} fotoğrafının kaynağı", ("Kamera", "Fotoğraf yükle"),
        default="Kamera", required=True, key=f"source_{side}_{revision}",
    )
    if source == "Kamera":
        photo = st.camera_input(f"{label} fotoğrafını çek", key=f"camera_{side}_{revision}",
                                resolution=CAMERA_RESOLUTION)
    else:
        photo = st.file_uploader(f"{label} fotoğrafını yükle", type=("jpg", "jpeg", "png"),
                                 key=f"photo_upload_{side}_{revision}",
                                 max_upload_size=MAX_UPLOAD_BYTES // (1024 * 1024))
    return None if photo is None else smaller_photo(photo.getvalue())


@st.cache_data(max_entries=8, show_spinner="Fotoğraf hazırlanıyor…")
def smaller_photo(raw: bytes) -> bytes:
    """Phone galleries hold 10 MB photos. An unreadable file is returned as it is and explained by the check."""
    try:
        return shrink_photo(raw)
    except ValueError:
        return raw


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
    if not keep_before:
        st.session_state.pop("before_photo", None)


def compare() -> None:
    st.subheader("Deneme çekimi")
    st.caption("Tek yüzü önce ve sonra çekip dene. Fotoğraflar kaydedilmez.")
    revision = st.session_state.setdefault("comparison_revision", 0)
    before_photo = st.session_state.get("before_photo")
    if before_photo is None:
        st.markdown("#### 1. Önce fotoğrafı")
        st.caption("Nesneyi düz zeminde ortala ve inceleyeceğin yüzü çek.")
        raw = select_photo("Önce", "before", revision)
        if raw is not None:
            try:
                show_shot_check(raw)
            except ValueError as error:
                st.warning(str(error))
                return
        if st.button("Sonra çekimine geç", key="keep_before", type="primary",
                     width="stretch", disabled=raw is None):
            st.session_state.before_photo = raw
            st.rerun()
        return

    before = before_photo
    saved = st.session_state.get("comparison")
    if saved is None:
        st.markdown("#### 2. Sonra fotoğrafı")
        st.caption("Aynı yüzü benzer ışık, açı ve uzaklıkta çek.")
        with st.expander("Önce fotoğrafına bak"):
            st.image(without_bars(before), alt="Hizalama için kullanılacak önce çekimi")
        after = select_photo("Sonra", "after", revision)
        if after is not None and after != before:
            try:
                show_shot_check(after, before)
            except ValueError as error:
                st.warning(str(error))
                return
        if st.button("Ortak alanı analiz et", type="primary", width="stretch",
                     key="compare_pair", disabled=after is None):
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
            status, note = judge(result, None)
            show_status(status)
            st.caption(note)
            show_comparison(result)
            with st.expander("Orijinal karşılaştırma fotoğrafları"):
                for label, raw in zip(("Önce", "Sonra"), st.session_state.comparison_inputs):
                    st.image(without_bars(raw), caption=label)
        if st.button("Aynı çekimleri yeniden analiz et", key="reanalyze_pair"):
            analyze_pair(*st.session_state.comparison_inputs, closeup=st.session_state.get("comparison_closeup", False))
            st.rerun()
        retry_before = st.session_state.get("retake_side") == "before"
        label = "Önce fotoğrafını değiştir" if retry_before else "Sonra fotoğrafını değiştir"
        if st.button(label, key="retake_after"):
            reset_comparison(keep_before=not retry_before)
            st.rerun()

    if st.button("Yeni deneme", key="reset_comparison", type="tertiary"):
        reset_comparison()
        st.rerun()


def examine_pair(before: bytes, after: bytes, *, closeup=False):
    """Return (result, None), or (None, issue) when the pair cannot support an answer."""
    try:
        if before == after:
            raise RetakeRequired("İki dosya aynı çekime ait.", code="duplicate_photo")
        inputs = []
        for side, raw in (("before", before), ("after", after)):
            try:
                inputs.append(decode_comparison_input(raw))
            except ValueError as error:
                raise RetakeRequired(str(error), side=side, code="invalid_photo") from error
        result = compare_photos(*inputs, closeup=closeup)
        if result.outlines:
            images, masks = zip(*result.outlines)
            product = agree_on_product(*images, masks=masks)
        else:
            product = agree_on_product(*inputs)
        result.outlines = None  # Only needed for the name; keeps saved results small.
        if product:
            result.diagnostics["product"] = asdict(product)
            result.diagnostics["product_zones"] = finding_zones(result.before_view, result.findings, product.name)
        return result, None
    except (ValueError, cv2.error) as error:
        structured = isinstance(error, RetakeRequired)
        return None, {
            "code": error.code if structured else "processing_error",
            "message": str(error) if structured else "Görüntü işlenemedi. İki çekimin de netliğini kontrol et.",
            "suggested_photo": error.side if structured else None,
            "diagnostics": error.diagnostics if structured else {},
        }


def analyze_pair(before, after, *, closeup=False) -> None:
    st.session_state.comparison_inputs = (before, after)
    st.session_state.comparison_closeup = closeup
    with st.spinner("Ortak alan analiz ediliyor…"):
        result, issue = examine_pair(before, after, closeup=closeup)
    st.session_state.comparison = (result, issue)
    if issue:
        st.session_state.retake_side = issue["suggested_photo"]


def show_inconclusive(issue, photos) -> None:
    st.warning(issue["message"], title="Otomatik sonuç belirsiz")
    st.caption("İstersen fotoğraflardan birini değiştir.")
    if issue["code"] != "invalid_photo":
        with st.expander("Önce ve sonra fotoğraflarını incele"):
            for label, photo in zip(("Önce", "Sonra"), photos):
                st.image(photo if issue["code"] == "processing_error" else without_bars(photo), caption=label, alt=f"Elle inceleme için {label.lower()} fotoğrafı")


def show_closeup(before_view, after_view, box) -> None:
    x, y, w, h = box
    pad = max(18, round(0.35 * max(w, h)))
    crop = np.s_[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
    left, right = st.columns(2)
    left.image(before_view[crop], channels="BGR", caption="Önce", alt="Seçilen bölgenin önceki görüntüsü")
    right.image(after_view[crop], channels="BGR", caption="Sonra", alt="Seçilen bölgenin işaretli görüntüsü")


def marked_picture(result, check_again) -> np.ndarray:
    picture = result.marked_view.copy()
    for x, y, w, h in check_again:
        cv2.rectangle(picture, (x - 4, y - 4), (x + w + 4, y + h + 4), (0, 220, 255), 2)
    return picture


def show_comparison(result, *, profile=None, ui_key="photo") -> None:
    prediction = result.diagnostics.get("product")
    if profile is None:
        profile = show_product(prediction, ui_key)
    filtered = result.diagnostics.get("local_shift_filtered_regions", 0)
    table = result.diagnostics.get("table_regions", 0)
    if table:
        st.info(f"Eşyanın dışında, zeminde kalan {table} fark hasar sayılmadı.")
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
    # Weak map regions were measured on photo pairs only, so videos do not show them.
    check_again = result.diagnostics.get("check_again_boxes", []) if ui_key == "photo" and not findings else []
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
    elif check_again:
        st.warning(f"Kesin bir hasar adayı yok, ama {len(check_again)} bölge önceki fotoğraftan biraz farklı. "
                   "Sarı çerçeveli yere yakından bak.")
    elif not overlays and not result.diagnostics.get("unconfirmed_video_regions") and not uncertain:
        st.info("İncelenen bölgelerde belirgin yapısal değişim adayı bulunmadı.")
    if not structural and result.diagnostics.get("viewpoint_shift", 0) >= VIEW_CHANGE:
        st.caption("Çekim açısı değişmiş görünüyor. Ürünün bütünüyle ezilmesi veya eğilmesi bu durumda "
                   "ayırt edilemeyebilir; emin olmak için aynı açıdan yeniden çek.")
    marked_view = marked_picture(result, check_again)
    st.image(
        marked_view, channels="BGR", caption="Yüzey ve kenar incelemesi",
        alt=f"Nesnede işaretlenen {result.region_count} inceleme bulgusu.",
    )
    for x, y, w, h in check_again[:2]:
        show_closeup(result.before_view, marked_view, (x, y, w, h))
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
            show_closeup(result.before_view, result.marked_view, finding.box)
            st.caption(f"İşaretin görüntüdeki en uzun boyutu yaklaşık {finding.extent_px} piksel.")
            if finding.learned_kind is not None:
                st.info(f"Öğrenilen hasar türü önerisi: {finding.learned_kind}. "
                        f"Model skoru {finding.learned_score:.2f}.")
    if result.novelty is not None:
        with st.expander("Benzerlik haritası"):
            st.image(novelty_picture(result.novelty, result.unmarked_view), channels="BGR",
                     alt="Her bölgenin önceki fotoğrafta benzeri olup olmadığını gösteren renkli harita")
            st.caption("Mavi: önceki fotoğrafta yakınında benzeri var. Sarı: emin değil. Kırmızı: benzeri bulunamadı. "
                       "Hasar kararı bu haritanın yanında kenar ve gölge kontrollerine de bakar.")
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


VIDEO_ORDER = (DAMAGE, LOOK, PARTIAL, CLEAN)


def video_status(view) -> str:
    """A change that could not be confirmed must never end up as "no change"."""
    status, _ = judge(view.result, None)
    return LOOK if view.unconfirmed and status in (PARTIAL, CLEAN) else status


def video_input(label: str, key: str):
    return st.file_uploader(
        label, type=VIDEO_EXTENSIONS, key=f"video_capture_{key}", max_upload_size=MAX_VIDEO_MB,
        help="Her aşama için kısa bir video dosyası yükle.",
    )


_SAMPLERS = ThreadPoolExecutor(2, thread_name_prefix="video")
_SAMPLES: OrderedDict[bytes, Future] = OrderedDict()
_SAMPLES_LOCK = Lock()


def video_frames(clip) -> Future:
    """Choose the frames in the background, starting as soon as a video has been uploaded."""
    identity = sha256(clip[0]).digest()
    with _SAMPLES_LOCK:
        if identity not in _SAMPLES:
            _SAMPLES[identity] = _SAMPLERS.submit(sample_video, *clip)
        _SAMPLES.move_to_end(identity)
        while len(_SAMPLES) > 4:
            _SAMPLES.popitem(last=False)
        return _SAMPLES[identity]


def examine_videos(first, second, key: str) -> None:
    waiting = [video_frames(clip) for clip in (first, second) if clip is not None]
    if len(waiting) < 2:
        return
    identity = tuple(sha256(clip[0]).digest() for clip in (first, second))
    state_key = f"video_review_{key}"
    if st.button("Videoları incele", key=f"video_analyze_{key}", type="primary", width="stretch"):
        with st.spinner("Net kareler seçiliyor ve benzer yüzler eşleştiriliyor…"):
            try:
                if identity[0] == identity[1]:
                    raise ValueError("İki dosya aynı videoya ait.")
                review = review_videos(*(frames.result() for frames in waiting))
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
        statuses = [video_status(view) for view in review.views]
        worst = min(range(len(statuses)), key=lambda i: VIDEO_ORDER.index(statuses[i]))
        show_status(statuses[worst])
        st.caption(f"{len(review.views)} kare çifti incelendi. Görüntüde kapalı kalan yüzler değerlendirilemez.")
        labels = [f"{i}. {status} · {view.before.second:.1f} sn / {view.after.second:.1f} sn"
                  for i, (view, status) in enumerate(zip(review.views, statuses), 1)]
        selected = st.selectbox("İncelenen kare çifti", labels, index=worst, key=f"video_view_{key}")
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
    st.subheader("Video ile doğrula")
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


def verify_page() -> None:
    st.subheader("Rapor doğrula")
    st.caption("Teslim raporunun veya eski kanıt ZIP'inin sonradan değiştirilip değiştirilmediğini kontrol eder.")
    uploaded = st.file_uploader("Rapor dosyası", type=["html", "zip"], key="verify_file",
                                max_upload_size=evidence.MAX_PACKAGE_BYTES // (1024 * 1024))
    if uploaded is None:
        return
    raw = uploaded.getvalue()
    try:
        if not raw.startswith(b"PK"):
            if shipments.report_is_genuine(raw):
                st.success("Rapor bu sistemde hazırlanmış ve sonradan değiştirilmemiş.")
            else:
                st.error("Rapor değiştirilmiş veya başka bir sistemde hazırlanmış.")
            return
        package = evidence.read_package(raw)
    except ValueError as error:
        st.warning(str(error))
        return
    except (OSError, sqlite3.Error):
        st.error("İmza anahtarı okunamadı.")
        return
    st.success("Paketin imzası ve fotoğraf özetleri doğrulandı.")
    st.text(package.item)
    st.caption(f"{package.stage} · {len(package.photos)} çekim")
    for view, photo in package.photos.items():
        with st.expander(view):
            st.caption(f"Kayıt zamanı (UTC) {photo.accepted_at}")
            st.image(photo.jpeg, alt=f"{view} için imzalı fotoğraf")
