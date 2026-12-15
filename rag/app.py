import streamlit as st
import os
import re
import base64
from io import BytesIO
from process_upload_pdf import process_uploaded_pdf, is_already_processed
from manual_search import download_pdf
from manual_sources import (
    available_backends,
    backend_errors,
    resolve_pdf,
    search_all,
    search_all_related,
)
from rag import RAG
from openai import OpenAI
from utility import NamedFile

openai_api_key = os.getenv("OPENAI_API_KEY")

# ----------------- Streamlit Setup -----------------
st.set_page_config(page_title="Equipment Manual Assistant", page_icon="🛠️")
st.title("🛠️ Equipment Manual Assistant")

# ----------------- Manual Search / Upload -----------------
st.markdown("### 🔍 Find an equipment manual")


@st.cache_data(show_spinner=False, ttl=3600)
def cached_search(query, limit=10):
    return search_all(query, limit=limit)


@st.cache_data(show_spinner=False, ttl=3600)
def cached_related(query, limit=6):
    return search_all_related(query, limit=limit)


@st.cache_data(show_spinner=False, ttl=3600)
def cached_resolve(identifier, url, source):
    return resolve_pdf({"identifier": identifier, "url": url, "source": source})


query_col, button_col = st.columns([4, 1])
with query_col:
    search_query = st.text_input(
        "Equipment name or model",
        placeholder="e.g. GE MAC 1200 service manual",
        label_visibility="collapsed",
    )
with button_col:
    search_clicked = st.button("Search", use_container_width=True)

_active = available_backends()
if _active == ["archive.org"]:
    st.caption(
        "Searching **archive.org** only — strong on older equipment, thin on "
        "current models. Add `GOOGLE_API_KEY` + `GOOGLE_CSE_ID`, or `BRAVE_API_KEY`, "
        "to `.env` to search the web as well."
    )
else:
    st.caption("Searching: " + ", ".join(f"**{name}**" for name in _active))

if search_clicked and search_query.strip():
    query = search_query.strip()
    with st.spinner("Searching archive.org..."):
        exact = cached_search(query)
        # Newer equipment is often not on archive.org at all. Rather than a bare
        # "nothing found", offer same-family manuals -- clearly marked, because
        # they document a different model.
        related = [] if exact else cached_related(query)

    st.session_state.search_results = exact or related
    st.session_state.results_are_related = bool(related) and not exact
    st.session_state.searched_for = query

    # A configured backend that failed should say so, rather than just
    # contributing nothing to the results.
    for backend_name, message in backend_errors().items():
        st.warning(f"**{backend_name}** returned no results — {message}")

    if not exact and not related:
        st.warning(
            f"No manual for “{query}” on archive.org. Its coverage is strongest "
            "for older equipment — for current models you'll usually need to "
            "upload the PDF below."
        )

if st.session_state.get("results_are_related") and st.session_state.get("search_results"):
    st.info(
        f"No exact match for “{st.session_state.get('searched_for', '')}”. "
        "These are manuals for **other models in the same family** — useful for "
        "shared subsystems, but they do not describe your exact device."
    )

manual_file = None
manual_filename = None

# ----------------- Pick a search result -----------------
results = st.session_state.get("search_results") or []
if results:
    source_badge = {"archive.org": "📚 archive.org", "google": "🌐 google", "brave": "🌐 brave"}
    options = {}
    for hit in results:
        year = f" ({hit['year']})" if hit.get("year") else ""
        badge = source_badge.get(hit.get("source", ""), hit.get("source", ""))
        extra = f"  ·  {hit['downloads']:,} downloads" if hit.get("downloads") else ""
        options[f"{hit['title']}{year}  ·  {badge}{extra}"] = hit

    chosen_label = st.radio("Select a manual:", list(options), index=0)
    chosen = options[chosen_label]

    best = cached_resolve(chosen.get("identifier"), chosen.get("url"), chosen.get("source", ""))
    if not best:
        st.warning(
            "Couldn't get a downloadable PDF for that result — it may be missing, "
            "too large, or not actually a PDF. Try another result."
        )
    else:
        size_text = f"{best['size']/1e6:.1f} MB" if best.get("size") else "size unknown"
        st.caption(f"📄 {best['name']} — {size_text} · {best['format'] or 'PDF'}")
        if st.button("⬇️ Download and process", type="primary"):
            progress_bar = st.progress(0.0, text="Downloading...")
            try:
                path = download_pdf(
                    best["url"],
                    filename=best["name"],
                    progress=lambda fraction: progress_bar.progress(
                        fraction, text=f"Downloading... {fraction:.0%}"
                    ),
                )
                progress_bar.progress(1.0, text="Downloaded")
                manual_filename = os.path.basename(path)
                manual_file = NamedFile(open(path, "rb"), manual_filename)
            except Exception as exc:  # noqa: BLE001
                progress_bar.empty()
                st.error(f"Download failed: {exc}")

# ----------------- Upload fallback -----------------
if not manual_file:
    uploaded_file = st.file_uploader("📄 …or upload a manual (PDF)", type=["pdf"])
    if uploaded_file:
        manual_file = uploaded_file
        manual_filename = uploaded_file.name

# ----------------- Process the manual -----------------
if manual_file and manual_filename:
    # Streamlit reruns this script on every interaction and the uploader keeps
    # its file, so an unguarded call here re-extracted and re-embedded the whole
    # PDF on every click.
    if is_already_processed(manual_filename):
        st.info(f"“{manual_filename}” is already processed — select it below.")
    else:
        status = st.status(f"Processing {manual_filename}...", expanded=True)
        try:
            processed_pdf_name = process_uploaded_pdf(
                manual_file, manual_filename, progress=status.write
            )
            status.update(label=f"✅ Added “{processed_pdf_name}”", state="complete")
            st.rerun()
        except Exception as exc:  # noqa: BLE001
            status.update(label=f"❌ Could not process: {exc}", state="error")

# ----------------- Manual Selection -----------------
# Only list folders that actually hold a built index -- "output/images" and any
# half-finished download are directories too, and selecting one used to crash.
def list_manuals(root="output"):
    if not os.path.isdir(root):
        return []
    return sorted(
        name for name in os.listdir(root)
        if os.path.isfile(os.path.join(root, name, "chunks.json"))
        and os.path.isfile(os.path.join(root, name, "faiss_index.index"))
    )


@st.cache_resource(show_spinner="Loading manual...")
def load_rag(manual_name):
    """Build the retriever once per manual instead of on every rerun."""
    return RAG(manual_name)


available_manuals = list_manuals()
if not available_manuals:
    st.info("No processed manuals yet. Search for one above, or upload a PDF.")
    st.stop()

selected_manual = st.selectbox("Choose a manual to ask questions from:", available_manuals)

# ----------------- Chatbot Section -----------------
if selected_manual:
    rag = load_rag(selected_manual)

    if "messages" not in st.session_state:
        st.session_state.messages = []

    st.chat_message("system").markdown(
        "🧠 Ask anything about your manual — type below, or record a question with 🎤."
    )

    def transcribe(audio_file):
        """Transcribe recorded audio with Whisper.

        The previous implementation used speech_recognition's sr.Microphone(),
        which needs PyAudio *and* records from the machine running the server --
        not the listener's browser. For anything but a local single-user run it
        captured the wrong microphone entirely. st.audio_input records in the
        browser and needs no native audio libraries.
        """
        # Read the bytes out rather than passing the widget's object straight
        # through: the API selects its decoder from the filename, and the
        # uploaded object's own name/position are not ours to rely on.
        audio_file.seek(0)
        payload = ("question.wav", audio_file.read(), "audio/wav")

        client = OpenAI()
        last_error = None
        for model in ("whisper-1", "gpt-4o-mini-transcribe"):
            try:
                result = client.audio.transcriptions.create(model=model, file=payload)
                return (result.text or "").strip()
            except Exception as exc:  # noqa: BLE001 - try the next model, then give up
                last_error = exc
        if last_error:
            raise last_error
        return ""

    voice_text = None
    with st.expander("🎤 Ask by voice"):
        # Browsers only grant microphone access in a secure context, so this
        # works on localhost or over HTTPS but not over a plain-HTTP LAN address.
        st.caption(
            "Your browser will ask for microphone permission. Recording needs "
            "`localhost` or HTTPS — over a plain `http://` network address the "
            "browser blocks it."
        )
        try:
            recording = st.audio_input("Record your question", key="voice_clip")
        except Exception as exc:  # noqa: BLE001 - never take the chat down with it
            recording = None
            st.warning(f"Voice input unavailable ({type(exc).__name__}). Type your question instead.")

        if recording is not None:
            # Transcribe each clip once; Streamlit reruns on every interaction.
            clip_id = getattr(recording, "file_id", None) or getattr(recording, "size", None)
            if st.session_state.get("last_clip") != clip_id:
                st.session_state.last_clip = clip_id
                try:
                    with st.spinner("Transcribing..."):
                        text = transcribe(recording)
                except Exception as exc:  # noqa: BLE001
                    text = ""
                    st.error(f"Transcription failed: {exc}")
                if text:
                    voice_text = text
                    st.success(f"Heard: “{text}”")
                else:
                    st.warning("Couldn't make out that recording — try again, or type it below.")

    typed_input = st.chat_input("Ask about the equipment manual...")
    user_input = typed_input or voice_text

    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})

        # top_k=1 gave the model a single passage to answer from; retrieval
        # evaluation (eval/) shows recall climbing from 0.60 at k=1 to 0.81 at k=5.
        try:
            with st.spinner("Searching the manual..."):
                llm_answer, images_to_send = rag.generate_response(user_input, top_k=5)
        except Exception as exc:  # noqa: BLE001 - surface the error, don't kill the app
            llm_answer, images_to_send = f"⚠️ Couldn't answer that: {exc}", []

        st.session_state.messages.append({
            "role": "assistant",
            "content": llm_answer,
            "images": images_to_send
        })

    def show_figure(figure):
        """Render one figure at its natural size, captioned where known."""
        try:
            data = base64.b64decode(figure["data"])
        except Exception as exc:  # noqa: BLE001
            st.warning(f"⚠️ Couldn't display figure: {exc}")
            return
        if figure.get("full_page"):
            # A scanned manual has no separate figures -- each page is one
            # photograph. Say so, rather than presenting a page as a diagram.
            caption = f"Full scan of page {figure.get('page')} (scanned manual — no separate figures)"
        else:
            caption = figure.get("caption") or (
                f"page {figure['page']}" if figure.get("page") else None
            )
        # Cap rather than stretch: upscaling a small crop to page width blurs it.
        st.image(BytesIO(data), caption=caption,
                 width=min(figure.get("width") or 700, 700))

    def render_answer(text, figures):
        """Print the answer, dropping each figure in where the text cites it."""
        by_ref = {f["ref"]: f for f in figures}
        shown = set()

        # Split on [FIGURE n] so text before a marker prints, then its image.
        for part in re.split(r"(\[FIGURE\s*\d+\])", text):
            marker = re.fullmatch(r"\[FIGURE\s*(\d+)\]", part.strip() or "")
            if marker:
                ref = int(marker.group(1))
                if ref in by_ref and ref not in shown:
                    show_figure(by_ref[ref])
                    shown.add(ref)
            elif part.strip():
                st.markdown(part)

        # Anything retrieved but never cited is kept available but folded away,
        # so it never buries the procedure.
        remaining = [f for f in figures if f["ref"] not in shown]
        if remaining:
            label = (
                f"📎 {len(remaining)} more figure(s) from these pages"
                if shown else
                f"📎 {len(remaining)} figure(s) from the cited pages"
            )
            with st.expander(label):
                for figure in remaining:
                    show_figure(figure)

    # Display Chat Messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                render_answer(msg["content"], msg.get("images") or [])
            else:
                st.markdown(msg["content"])
