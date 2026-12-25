"""Start screen: send an item, receive it, or use one of the smaller tools."""

import hmac
import os

import streamlit as st

from comparison_pages import compare, show_camera_access_hint, verify_page, video_page
from shipment_pages import guarded, receiver_page, sender_page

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


def practice_page() -> None:
    show_camera_access_hint()
    compare()


PAGES = {"gonder": lambda: guarded(sender_page), "al": lambda: guarded(receiver_page),
         "deneme": practice_page, "video": video_page, "dogrula": verify_page}


def go(page: str | None) -> None:
    """The page lives in the address, so refreshing the phone keeps the person's place."""
    st.query_params.pop("gonderi", None)
    if page is None:
        st.query_params.pop("sayfa", None)
    else:
        st.query_params["sayfa"] = page
    st.rerun()


def home() -> None:
    st.title("Eşya Durum Denetimi")
    st.caption("Eşyayı gönderirken ve teslim alırken fotoğraflayıp farkları bulur.")
    if st.button("Gönderiyorum", key="go_send", icon=":material/outbox:", type="primary", width="stretch"):
        go("gonder")
    st.caption("Eşyayı yola çıkmadan önce fotoğrafla ve alıcı için kod al.")
    if st.button("Teslim alıyorum", key="go_receive", icon=":material/move_to_inbox:", type="primary", width="stretch"):
        go("al")
    st.caption("Göndericinin kodunu gir, eşyayı fotoğrafla ve farkları gör.")
    st.divider()
    for page, label, icon, about in (
        ("video", "Video ile doğrula", "videocam", "Önce ve sonra videosunu yükle, benzer kareler karşılaştırılsın."),
        ("deneme", "Deneme çekimi", "photo_camera", "Işığı, zemini ve kadrajı dene. Hiçbir şey kaydedilmez."),
        ("dogrula", "Rapor doğrula", "verified", "Teslim raporu sonradan değiştirilmiş mi, kontrol et."),
    ):
        if st.button(label, key=f"go_{page}", icon=f":material/{icon}:", width="stretch"):
            go(page)
        st.caption(about)


access_code = os.environ.get("ESYA_GIRIS_KODU")  # Only set while the phone address is open.
owner = not access_code or hmac.compare_digest(st.query_params.get("kod", "").encode(), access_code.encode())
page = st.query_params.get("sayfa")
if not owner or (page is None and "gonderi" in st.query_params):
    PAGES["al"]()  # A receiver's QR code opens one shipment and nothing else.
elif page in PAGES:
    if st.button("Ana sayfa", key="go_home", icon=":material/arrow_back:", type="tertiary"):
        go(None)
    PAGES[page]()
else:
    home()
