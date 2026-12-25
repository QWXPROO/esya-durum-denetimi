"""Sender and receiver screens: photograph every side, then compare both sets."""

from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from hashlib import sha256
from threading import Lock
from urllib.parse import urlsplit
import sqlite3

import streamlit as st

import evidence
import shipments
from comparison_pages import (CAMERA_RESOLUTION, examine_pair, judge, marked_picture, show_camera_access_hint,
                              show_comparison, show_inconclusive, show_shot_check, show_status, without_bars)
from shipments import CLEAN, DAMAGE, LOOK, MISSING, PARTIAL, RECEIVER, RETAKE, SENDER

STORE_ERROR = "Kayıt klasörüne ulaşılamadı. Laptoptaki uygulamayı kontrol et."
_WORKERS = ThreadPoolExecutor(6, thread_name_prefix="karsilastirma")  # One per side of the product.
_JOBS: OrderedDict[tuple[bytes, bytes], Future] = OrderedDict()
_JOBS_LOCK = Lock()


def comparison_job(before: bytes, after: bytes) -> Future:
    """Compare in the background. The same two photos are never analysed twice."""
    key = sha256(before).digest(), sha256(after).digest()
    with _JOBS_LOCK:
        if key not in _JOBS:
            _JOBS[key] = _WORKERS.submit(examine_pair, before, after)
        _JOBS.move_to_end(key)
        while len(_JOBS) > 24:
            _JOBS.popitem(last=False)
        return _JOBS[key]


def open_shipment(record: dict | None) -> None:
    if record is None:
        st.query_params.pop("gonderi", None)
    else:
        st.query_params["gonderi"] = record["code"]
    st.rerun()


def photo_step(record: dict, side: str, views, reference: dict) -> bool:
    """Photograph the next side. Returns False when every side is photographed or skipped."""
    done = record[side]
    again = st.session_state.get(f"again_{side}_{record['code']}")
    waiting = [view for view in views if view not in done["photos"] and view not in done["skipped"]]
    view = again if again in views else (waiting[0] if waiting else None)
    if view is None:
        return False
    show_camera_access_hint()
    st.progress(views.index(view) / len(views), text=f"{views.index(view) + 1} / {len(views)}")
    st.markdown(f"#### {view} yüzünü çek")
    if view in reference:
        st.image(without_bars(reference[view]), caption="Göndericinin fotoğrafı. Aynı açıdan ve uzaklıktan çek.", width=180,
                 alt=f"Göndericinin {view.lower()} fotoğrafı")
    else:
        st.caption("Eşyanın tamamı kadrajda olsun. Düz ve zıt renkli bir zemin kullan.")
    shot_number = st.session_state.get("shot_number", 0)
    photo = st.camera_input(f"{view} yüzü", key=f"shot_{side}_{record['code']}_{view}_{shot_number}",
                            resolution=CAMERA_RESOLUTION, label_visibility="collapsed")
    if photo is None:
        st.caption("Kameranın altındaki \"Take Photo\" düğmesiyle çek. Kamera açılmazsa tarayıcıda izin ver.")
    problem = None
    if photo is not None:
        raw = photo.getvalue()
        try:
            if not raw.startswith(b"\xff\xd8"):
                raise ValueError("Kamera JPEG fotoğraf göndermedi. Yeniden çek.")
            problem = show_shot_check(raw, reference.get(view))
        except ValueError as error:
            st.warning(str(error))
            return True
        if raw in shipments.photos(record, side).values() or raw in reference.values():
            st.warning("Bu fotoğraf zaten kullanıldı. Yeni bir fotoğraf çek.")
            return True
    if st.button("Yine de kullan" if problem else "Fotoğrafı kullan", key="use_shot", type="primary",
                 width="stretch", disabled=photo is None):
        shipments.add_photo(record, side, view, raw)
        if view in reference:
            comparison_job(reference[view], raw)  # Start now, so the result is nearly ready at the end.
        leave_step(record, side)
    if again:
        if st.button("Vazgeç", key="keep_old_shot", type="tertiary"):
            leave_step(record, side)
    else:
        if st.button("Bu yüzü atla", key="skip_view"):
            shipments.skip(record, side, [view])
            leave_step(record, side)
        if done["photos"] and len(waiting) > 1 and st.button("Kalanları atla", key="skip_rest", type="tertiary"):
            shipments.skip(record, side, waiting)
            leave_step(record, side)
    return True


def leave_step(record: dict, side: str) -> None:
    st.session_state.pop(f"again_{side}_{record['code']}", None)
    st.session_state.shot_number = st.session_state.get("shot_number", 0) + 1
    st.rerun()


def review_photos(record: dict, side: str, views) -> None:
    pictures = shipments.photos(record, side)
    for view in views:
        with st.container(border=True):
            if view in pictures:
                st.image(without_bars(pictures[view]), caption=view, width=220, alt=f"{view} yüzü")
            else:
                st.caption(f"{view} · fotoğraf yok")
            label = f"{view} yüzünü yeniden çek" if view in pictures else f"{view} yüzünü çek"
            if st.button(label, key=f"redo_{view}"):
                st.session_state[f"again_{side}_{record['code']}"] = view
                st.rerun()


def sender_page() -> None:
    st.subheader("Gönderiyorum")
    record = shipments.load(st.query_params.get("gonderi"))
    if record is None:
        with st.form("new_shipment"):
            item = st.text_input("Ne gönderiyorsun?", max_chars=80, placeholder="Örnek: Beyaz oyuncu faresi")
            if st.form_submit_button("Fotoğraf çekmeye başla", type="primary", width="stretch"):
                if item.strip():
                    open_shipment(shipments.create(item.strip()))
                st.warning("Eşyanın adını yaz.")
        saved = shipments.list_all()
        if saved:
            st.markdown("#### Gönderilerim")
            for old in saved:
                if old[RECEIVER]["sealed_at"]:
                    state = "Teslim edildi"
                else:
                    state = "Alıcı bekleniyor" if old[SENDER]["sealed_at"] else "Çekim yarım kaldı"
                if st.button(f'{old["item"]} · {state} · {shipments.local_time(old["created_at"])}',
                             key=f'open_{old["code"]}', width="stretch"):
                    open_shipment(old)
        return

    st.text(f'Eşya: {record["item"]}')
    if record[SENDER]["sealed_at"] is None:
        if not photo_step(record, SENDER, evidence.CAPTURE_VIEWS, {}):
            st.markdown("#### Fotoğrafları kontrol et")
            if record[SENDER]["photos"]:
                st.caption("Belgeledikten sonra fotoğraflar değiştirilemez.")
                if st.button("Gönderiyi belgele", key="seal_sender", type="primary", width="stretch"):
                    shipments.seal(record, SENDER)
                    st.rerun()
            else:
                st.warning("En az bir yüzün fotoğrafını çek.")
            review_photos(record, SENDER, evidence.CAPTURE_VIEWS)
        with st.popover("Gönderiyi sil"):
            st.caption("Bu yarım gönderi ve fotoğrafları silinir, geri alınamaz.")
            if st.button("Evet, sil", key="discard"):
                shipments.discard_draft(record)
                open_shipment(None)
        return

    if record[RECEIVER]["sealed_at"]:
        show_delivery(record)
    else:
        st.success(f'Gönderi belgelendi · {shipments.local_time(record[SENDER]["sealed_at"])}')
        share_with_receiver(record["code"])
        with st.expander("Gönderdiğin fotoğraflar"):
            for view, jpeg in shipments.photos(record, SENDER).items():
                st.image(without_bars(jpeg), caption=view, width=260, alt=f"{view} yüzü")
    if st.button("Gönderilerime dön", key="close_shipment"):
        open_shipment(None)


def share_with_receiver(code: str) -> None:
    st.markdown("#### Alıcıya bunu ver")
    st.code(code, language=None)
    address = urlsplit(st.context.url or "")
    base = f"https://{address.netloc}/" if address.scheme == "https" else shipments.phone_address()
    if base is None:
        st.info("Alıcı kendi telefonuyla açacaksa masaüstündeki \"Telefon QR\" kısayolunu çalıştır ve bu sayfayı yenile. "
                "Bu laptopta teslim alacaksa ana sayfadan \"Teslim alıyorum\" seçip kodu yazsın.")
        return
    link = f"{base}?gonderi={code}"
    st.image(shipments.qr_picture(link), width=260, alt="Alıcının okutacağı QR kod")
    st.caption("QR yalnız bu gönderiyi açar. Laptop açık olmalı. QR eskirse kod yine geçerlidir.")
    with st.expander("Bağlantı olarak gönder"):
        st.code(link, language=None)


def receiver_page() -> None:
    st.subheader("Teslim alıyorum")
    asked = st.query_params.get("gonderi")
    record = shipments.load(asked)
    if record is None or record[SENDER]["sealed_at"] is None:
        if asked:
            st.warning("Bu kodla hazır bir gönderi bulunamadı. Kodu göndericiden kontrol et.")
        with st.form("find_shipment"):
            typed = st.text_input("Gönderi kodu", max_chars=12, placeholder="Örnek: K7MP-4XQ2")
            if st.form_submit_button("Gönderiyi aç", type="primary", width="stretch"):
                st.query_params["gonderi"] = shipments.clean_code(typed) or typed.strip() or "-"
                st.rerun()
        return
    st.text(f'Eşya: {record["item"]}')
    if record[RECEIVER]["sealed_at"]:
        show_delivery(record)
        return
    before = shipments.photos(record, SENDER)
    views = tuple(before)
    st.caption(f'Gönderici {len(views)} yüzü {shipments.local_time(record[SENDER]["sealed_at"])} tarihinde belgeledi.')
    if photo_step(record, RECEIVER, views, before):
        return
    if not record[RECEIVER]["photos"]:
        st.warning("En az bir yüzün fotoğrafını çek.")
        review_photos(record, RECEIVER, views)
        return
    compare_shipment(record, views, before)


def compare_shipment(record: dict, views, before: dict) -> None:
    after = shipments.photos(record, RECEIVER)
    asked = f"asked_{record['code']}"
    wanted = [sha256(jpeg).digest() for jpeg in after.values()]
    if st.session_state.get(asked) != wanted:
        if not st.button("Karşılaştır", key="compare_shipment", type="primary", width="stretch"):
            st.markdown("#### Fotoğrafları kontrol et")
            review_photos(record, RECEIVER, views)
            return
        bar = st.progress(0.0, text="Karşılaştırılıyor…")
        jobs = {view: comparison_job(before[view], after[view]) for view in after}
        for number, (view, job) in enumerate(jobs.items()):
            bar.progress(number / len(jobs), text=f"{view} yüzü karşılaştırılıyor…")
            job.result()
        st.session_state[asked] = wanted
        st.rerun()

    compared = {view: comparison_job(before[view], after[view]).result() for view in after}
    results = {view: judge(*compared[view]) if view in after
               else (MISSING, "Alıcı bu yüzün fotoğrafını çekmedi.") for view in views}
    st.markdown("#### Sonuç")
    show_results(results)
    chosen = st.segmented_control("Ayrıntısını gör", list(after), key=f"detail_{record['code']}",
                                  default=worst_view({view: results[view] for view in after}), required=True)
    result, issue = compared[chosen]
    if issue:
        show_inconclusive(issue, (before[chosen], after[chosen]))
    else:
        show_comparison(result, profile=likely_product(compared.values()), ui_key="photo")
        with st.expander("Orijinal fotoğraflar"):
            st.image(without_bars(before[chosen]), caption="Gönderici")
            st.image(without_bars(after[chosen]), caption="Alıcı")
    if st.button(f"{chosen} yüzünü yeniden çek", key="redo_chosen"):
        st.session_state[f"again_{RECEIVER}_{record['code']}"] = chosen
        st.rerun()
    missing = [view for view in views if view not in after]
    if missing and st.button("Eksik yüzleri çek", key="take_missing"):
        record[RECEIVER]["skipped"] = []
        shipments.save(record)
        st.rerun()
    st.divider()
    st.caption("Tamamladıktan sonra fotoğraflar ve sonuç değiştirilemez.")
    if st.button("Teslimi tamamla", key="finish_delivery", type="primary", width="stretch"):
        marked = {view: marked_picture(result, [] if result.findings else result.diagnostics.get("check_again_boxes", []))
                  for view, (result, _) in compared.items() if result is not None}
        shipments.finish(record, results, marked)
        st.rerun()


def likely_product(entries) -> str:
    """One photo can be misread, so add up the scores of all sides."""
    scores = {}
    for result, _ in entries:
        product = result.diagnostics.get("product") if result is not None else None
        if product:
            scores[product["name"]] = scores.get(product["name"], 0) + product["score"]
    return max(scores, key=scores.get) if scores else "Genel ürün"


def worst_view(results: dict) -> str:
    order = (DAMAGE, LOOK, RETAKE, PARTIAL, CLEAN)
    return min(results, key=lambda view: order.index(results[view][0]))


def show_results(results: dict) -> None:
    for view, (status, note) in results.items():
        with st.container(border=True):
            st.markdown(f"**{view}**")
            show_status(status)
            st.caption(note)


def show_delivery(record: dict) -> None:
    st.success(f'Teslim tamamlandı · {shipments.local_time(record[RECEIVER]["sealed_at"])}')
    show_results(record["results"])
    st.download_button("Teslim raporunu indir", shipments.report_bytes(record),
                       file_name=f'teslim-raporu-{record["code"]}.html', mime="text/html",
                       key="download_report", on_click="ignore", type="primary", width="stretch")
    st.caption("Rapor iki tarafın fotoğraflarını ve sonuçları içerir. Tarayıcıda açılır.")


def guarded(page) -> None:
    try:
        page()
    except ValueError as error:
        st.error(str(error))
    except (OSError, sqlite3.Error):
        st.error(STORE_ERROR)
