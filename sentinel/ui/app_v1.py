"""MedTech Sentinel — fleet risk dashboard + troubleshooting copilot.

Run (from break_the_barrier/app/):
    ~/.venvs/predmaint/bin/python -m streamlit run ui/app.py
"""

from __future__ import annotations

import base64
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent.parent
for sub in ("models", "copilot", "data"):
    p = str(APP_DIR / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from audit import latest_decisions, load_log  # noqa: E402
from audit import record as audit_record  # noqa: E402
from forecast import eta_days, predict_week_volume  # noqa: E402
from priority import prioritize  # noqa: E402
from risk_score import score_fleet  # noqa: E402
from work_orders import RISK_THRESHOLD, generate_work_orders  # noqa: E402

SIM_OUT = APP_DIR / "simulator" / "out"
MAUDE_STATS = APP_DIR / "data" / "maude_stats.json"

# Downtime economics (editable in the sidebar): hours of unplanned downtime
# avoided per caught failure, and downtime cost per hour by department.
DEFAULT_HOURS_SAVED = 20  # reactive repair turnaround (~24h) vs planned swap (~4h)
DEPT_COST_PER_HOUR = {
    "OR": 2000, "ICU": 500, "ED": 400, "NICU": 500,
    "Telemetry": 150, "Med-Surg": 150, "Radiology": 350,
}

# Palette (dataviz reference instance, light mode)
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK_MUTED, GRIDLINE = "#898781", "#e1e0d9"
STATUS = {  # icon + label + color: color never carries meaning alone
    "Critical": ("🔴", "#d03b3b"),
    "Serious": ("🟠", "#ec835a"),
    "Warning": ("🟡", "#fab219"),
    "Good": ("🟢", "#0ca30c"),
}

st.set_page_config(page_title="MedTech Sentinel", page_icon="🩺", layout="wide")


def status_of(risk: int) -> str:
    if risk >= 70:
        return "Critical"
    if risk >= 40:
        return "Serious"
    if risk >= 20:
        return "Warning"
    return "Good"


@st.cache_data
def load_alarm_frame(live_stamp: float = 0.0) -> pd.DataFrame:
    """Batch alarms + whatever the live stream has appended so far.
    live_stamp (the stream file's mtime) busts the cache as new events land."""
    df = pd.read_csv(SIM_OUT / "alarms.csv", parse_dates=["timestamp"])
    live = SIM_OUT / "live_alarms.csv"
    if live.exists():
        ldf = pd.read_csv(live, parse_dates=["timestamp"])
        if not ldf.empty:
            df = pd.concat([df, ldf], ignore_index=True).sort_values("timestamp")
    df["signature"] = df["alarm"] >= 900
    return df


@st.cache_data
def fleet_at(now_iso: str) -> pd.DataFrame:
    rows = score_fleet(
        SIM_OUT / "alarms.csv", SIM_OUT / "fleet.json", now=datetime.fromisoformat(now_iso)
    )
    df = pd.DataFrame(rows)
    df["status"] = df["risk"].map(status_of)
    df["Status"] = df["status"].map(lambda s: f"{STATUS[s][0]} {s}")
    return df


@st.cache_data
def maude_stats() -> dict:
    import json

    return json.loads(MAUDE_STATS.read_text()) if MAUDE_STATS.exists() else {}


LIVE_FILE = SIM_OUT / "live_alarms.csv"
live_stamp = LIVE_FILE.stat().st_mtime if LIVE_FILE.exists() else 0.0
alarms = load_alarm_frame(live_stamp)
t_min, t_max = alarms["timestamp"].min(), alarms["timestamp"].max()

st.title("🩺 MedTech Sentinel")
st.caption("Predictive maintenance for hospital biomedical equipment — demo fleet")

slider_col, play_col = st.columns([4, 1])
with slider_col:
    now = st.slider(
        "Fleet view at",
        min_value=t_min.to_pydatetime() + timedelta(days=14),
        max_value=t_max.to_pydatetime(),
        value=t_max.to_pydatetime() - timedelta(days=11),
        step=timedelta(hours=12),
        format="MMM D, HH:mm",
    )
with play_col:
    st.write("")
    live_mode = st.toggle(
        "🔴 Live feed",
        help="Follow the streaming alarm feed in real time (run "
        "simulator/live_stream.py to feed it).",
    )
    replay = st.toggle(
        "▶ Live replay",
        help="Auto-advance time to watch risk build and work orders appear.",
        disabled=live_mode,
    )
if live_mode:
    now = t_max.to_pydatetime()
    streaming = LIVE_FILE.exists()
    st.caption(
        f"🔴 **LIVE** — fleet as of **{now:%b %d, %H:%M}**"
        + ("" if streaming else " · *no stream running — start simulator/live_stream.py*")
    )
elif replay:
    if "replay_now" not in st.session_state:
        st.session_state.replay_now = now
    now = min(st.session_state.replay_now, t_max.to_pydatetime())
    st.caption(f"⏵ Replaying — fleet as of **{now:%b %d, %H:%M}**")
else:
    st.session_state.pop("replay_now", None)
fleet = fleet_at(now.isoformat())

# ---- ETAs (flagged devices only: ETA refines an alert, it never creates one)
flagged = fleet[fleet.risk >= RISK_THRESHOLD]
past = alarms[alarms.timestamp <= now]


def device_events(serial: str) -> list:
    return [(t.to_pydatetime(), a) for t, a in
            past[past.serial == serial][["timestamp", "alarm"]].itertuples(index=False)]


etas: dict = {s: eta_days(device_events(s), now) for s in flagged.serial}
prioritized = prioritize(fleet.to_dict("records"))
orders = generate_work_orders(prioritized, etas, now)
decisions = latest_decisions()

with st.sidebar:
    st.header("Technician")
    tech_name = st.text_input("Signed in as", value="Tech-1")
    st.header("Downtime economics")
    hours_saved = st.number_input(
        "Unplanned downtime hours avoided per caught failure",
        min_value=1, max_value=72, value=DEFAULT_HOURS_SAVED,
    )
    st.caption(
        "Default: reactive repair turnaround (~24h) minus a planned swap (~4h). "
        "Per-hour cost varies by department (OR highest)."
    )
avoided_cost = sum(
    DEPT_COST_PER_HOUR.get(o["department"], 150) * hours_saved for o in orders
)

# ---- Stat tiles ----
c1, c2, c3, c4, c5 = st.columns(5)
recent48 = alarms[(alarms.timestamp <= now) & (alarms.timestamp > now - timedelta(hours=48))]
c1.metric("Devices monitored", len(fleet))
c2.metric("Devices flagged", len(flagged))
c3.metric("Open work orders", len(orders))
c4.metric("Fault-signature alarms (48h)", int(recent48.signature.sum()))
c5.metric("Projected avoided downtime cost", f"${avoided_cost:,.0f}")

tab_fleet, tab_map, tab_orders, tab_audit, tab_copilot = st.tabs(
    ["Fleet risk", "Floor map", "Work orders", "Audit trail", "Troubleshooting copilot"]
)


def floor_map_html(fleet_df: pd.DataFrame) -> str:
    """Hospital floor map as inline SVG. Devices needing attention pulse."""
    width, row_h, left, right_pad = 900, 58, 70, 30
    floors = [5, 4, 3, 2, 1]
    height = row_h * len(floors) + 60
    x_span = width - left - right_pad

    dots = []
    seen_cells: dict = {}
    for _, d in fleet_df.iterrows():
        loc = d.get("location") or ""
        try:
            floor = int(loc.split("Floor ")[1].split(" ")[0])
            room = int(loc[-2:])
        except (IndexError, ValueError):
            floor, room = 1, 1
        jitter = seen_cells.get((floor, room), 0)
        seen_cells[(floor, room)] = jitter + 1
        x = left + (room - 1) / 39 * x_span + (jitter % 3) * 9
        y = 30 + (5 - floor) * row_h + row_h / 2 + (jitter // 3) * 9
        color = STATUS[d["status"]][1]
        pulse = d["status"] in ("Critical", "Serious")
        halo = (
            f'<circle class="halo" cx="{x:.0f}" cy="{y:.0f}" r="7" '
            f'fill="none" stroke="{color}" stroke-width="2"/>'
            if pulse
            else ""
        )
        title = (
            f"{d['serial']} · {d['device_type']} · {d['department']} · "
            f"risk {d['risk']}/100 ({d['status']})"
        )
        dots.append(
            f'<g>{halo}<circle cx="{x:.0f}" cy="{y:.0f}" r="7" fill="{color}" '
            f'stroke="#fcfcfb" stroke-width="1.5"/><title>{title}</title></g>'
        )

    floor_rows = "".join(
        f'<line x1="{left - 10}" y1="{30 + (5 - f) * row_h + row_h}" '
        f'x2="{width - right_pad}" y2="{30 + (5 - f) * row_h + row_h}" '
        f'stroke="#e1e0d9" stroke-width="1"/>'
        f'<text x="10" y="{30 + (5 - f) * row_h + row_h / 2 + 5}" '
        f'font-size="13" fill="#898781">Floor {f}</text>'
        for f in floors
    )
    legend = "".join(
        f'<circle cx="{left + i * 150}" cy="{height - 12}" r="6" fill="{hexc}"/>'
        f'<text x="{left + i * 150 + 12}" y="{height - 7}" font-size="12" '
        f'fill="#52514e">{icon} {name}</text>'
        for i, (name, (icon, hexc)) in enumerate(STATUS.items())
    )
    return f"""
<div style="font-family: system-ui, -apple-system, sans-serif;">
<style>
  .halo {{ animation: ping 1.6s ease-out infinite; transform-box: fill-box;
           transform-origin: center; }}
  @keyframes ping {{
    0%   {{ transform: scale(1);   opacity: 0.9; }}
    80%  {{ transform: scale(2.6); opacity: 0;   }}
    100% {{ transform: scale(2.6); opacity: 0;   }}
  }}
</style>
<svg viewBox="0 0 {width} {height}" style="width:100%;background:#fcfcfb;
     border:1px solid #e1e0d9;border-radius:8px;">
  <text x="10" y="18" font-size="13" fill="#52514e">Building A — rooms left to right; hover a device for details</text>
  {floor_rows}{"".join(dots)}{legend}
</svg></div>"""

with tab_fleet:
    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("Risk-ranked fleet")
        fleet_view = fleet.copy()
        fleet_view["ETA"] = fleet_view.serial.map(
            lambda s: (
                "imminent" if etas.get(s) == 0.0
                else f"~{etas[s]:.0f} d" if etas.get(s) is not None
                else ""
            )
        )
        table = fleet_view[
            ["Status", "risk", "ETA", "serial", "device_type", "department", "recent_alarms"]
        ].rename(
            columns={
                "risk": "Risk",
                "serial": "Serial",
                "device_type": "Device",
                "department": "Dept",
                "recent_alarms": "Alarms 48h",
            }
        )
        st.dataframe(
            table,
            hide_index=True,
            height=460,
            column_config={
                "Risk": st.column_config.ProgressColumn(
                    "Risk", min_value=0, max_value=100, format="%d"
                )
            },
        )

    with right:
        st.subheader("Device digital twin")
        device = st.selectbox(
            "Device", fleet["serial"] + " — " + fleet["device_type"], label_visibility="collapsed"
        )
        serial = device.split(" — ")[0]
        row = fleet[fleet.serial == serial].iloc[0]
        pri_row = next(p for p in prioritized if p["serial"] == serial)
        icon, _ = STATUS[row["status"]]
        week_vol = predict_week_volume(device_events(serial), now)
        st.markdown(
            f"**{row.device_type}** · installed {row.install_year}  \n"
            f"📍 {row.get('location', row.department)} ({row.department}) · "
            f"in use **{row.get('utilization_hours_per_day', '—')}h/day** · "
            f"last PM {row.get('last_pm_date', '—')}  \n"
            f"{icon} **{row['status']}** — risk {row.risk}/100 · "
            f"maintenance priority **{pri_row['priority']}/100** · "
            f"healthy backups in dept: {pri_row['healthy_backups']}  \n"
            f"Predicted alarms next 7 days: "
            f"**{week_vol if week_vol is not None else '—'}**"
            + (
                f" · predicted failure in ~{etas[serial]} days"
                if etas.get(serial) not in (None,)
                else ""
            )
        )

        with st.expander("🔧 Maintenance history"):
            hist = row.get("maintenance_history") or []
            if hist:
                st.dataframe(pd.DataFrame(hist), hide_index=True, use_container_width=True)
            else:
                st.caption("No recorded maintenance events.")

        with st.expander("🛡 FDA advisories — live openFDA recall data"):
            from fda_live import get_recalls

            @st.cache_data(ttl=3600, show_spinner=False)
            def _recalls(family: str) -> dict:
                return get_recalls(family)

            entry = _recalls(row.manual_family)
            recalls = entry.get("recalls", [])
            if recalls:
                open_recalls = [
                    r for r in recalls if r["status"].lower().startswith("open")
                ]
                st.markdown(
                    f"**{len(open_recalls)} open recall(s)** among the "
                    f"{len(recalls)} most recent for this device family:"
                )
                for r in recalls[:4]:
                    badge = "🟠" if r["status"].lower().startswith("open") else "⚪"
                    st.markdown(
                        f"{badge} **{r['date']}** · {r['status']} — {r['product']}  \n"
                        f"<small>{r['reason'][:220]}…</small>",
                        unsafe_allow_html=True,
                    )
            else:
                st.caption("No recent FDA recalls found for this device family.")

        window = alarms[(alarms.serial == serial) & (alarms.timestamp <= now)].copy()
        window = window[window.timestamp > now - timedelta(days=21)]
        window["day"] = window.timestamp.dt.floor("D")
        daily = (
            window.groupby(["day", "signature"]).size().reset_index(name="count")
        )
        daily["Alarm type"] = daily.signature.map(
            {False: "Routine", True: "Fault signature"}
        )
        chart = (
            alt.Chart(daily)
            .mark_bar(width=14, cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("day:T", title=None, axis=alt.Axis(grid=False, labelColor=INK_MUTED)),
                y=alt.Y(
                    "count:Q",
                    title="Alarms / day",
                    axis=alt.Axis(gridColor=GRIDLINE, labelColor=INK_MUTED),
                ),
                color=alt.Color(
                    "Alarm type:N",
                    scale=alt.Scale(
                        domain=["Routine", "Fault signature"], range=[BLUE, ORANGE]
                    ),
                    legend=alt.Legend(orient="top", title=None),
                ),
                tooltip=[
                    alt.Tooltip("day:T", title="Day"),
                    alt.Tooltip("Alarm type:N"),
                    alt.Tooltip("count:Q", title="Alarms"),
                ],
            )
            .properties(height=260)
        )
        st.altair_chart(chart, use_container_width=True)
        with st.expander("Data table"):
            st.dataframe(
                daily.pivot_table(
                    index="day", columns="Alarm type", values="count", fill_value=0
                ),
                use_container_width=True,
            )

        # Real-world weak points for this device family (FDA MAUDE)
        fam_stats = maude_stats().get(row.manual_family, {})
        if fam_stats.get("problems"):
            st.markdown(
                f"**Known weak points** — {fam_stats['total']:,} FDA MAUDE reports "
                f"for this device family"
            )
            weak = pd.DataFrame(fam_stats["problems"], columns=["Problem", "Reports"])
            weak_chart = (
                alt.Chart(weak)
                .mark_bar(height=14, cornerRadiusEnd=4)
                .encode(
                    x=alt.X(
                        "Reports:Q",
                        axis=alt.Axis(gridColor=GRIDLINE, labelColor=INK_MUTED),
                    ),
                    y=alt.Y(
                        "Problem:N",
                        sort="-x",
                        title=None,
                        axis=alt.Axis(labelColor=INK_MUTED, labelLimit=220),
                    ),
                    color=alt.value(BLUE),
                    tooltip=["Problem:N", "Reports:Q"],
                )
                .properties(height=28 * len(weak))
            )
            st.altair_chart(weak_chart, use_container_width=True)

with tab_map:
    st.subheader("Live fleet floor map")
    st.caption(
        "Pulsing devices are at serious or critical risk — the ones a biomed "
        "tech should walk to first. Hover any dot for device details."
    )
    import streamlit.components.v1 as components

    components.html(floor_map_html(fleet), height=420)

FACTOR_LABELS = {
    "failure": "failure probability",
    "criticality": "clinical criticality",
    "demand": "patient demand",
    "backup": "backup scarcity",
}

with tab_orders:
    st.subheader("Recommended work orders — awaiting technician authorization")
    st.caption(
        "The system only recommends. A technician approves or defers every "
        "order; every decision is logged to the audit trail."
    )
    if not orders:
        st.success("No devices above the risk threshold at this time. ✅")
    for o in orders:
        decision = decisions.get(o["id"])
        with st.container(border=True):
            head, badge = st.columns([3, 1])
            head.markdown(
                f"**{o['id']}** — {o['device_type']} `{o['serial']}`  \n"
                f"📍 {o['location'] or o['department']} ({o['department']})"
            )
            badge.markdown(f"**{o['priority']}**")
            eta_txt = (
                "imminent" if o["eta_days"] == 0.0
                else f"~{o['eta_days']:.0f} days" if o["eta_days"] is not None
                else "n/a (no clear trend)"
            )
            factors = " · ".join(
                f"{FACTOR_LABELS[k]} {v:.0%}" for k, v in o["priority_factors"].items()
            )
            st.markdown(
                f"Risk **{o['risk']}/100** · predicted failure: **{eta_txt}** · "
                f"suspected mode: **{o['failure_mode']}**  \n"
                f"Priority **{o['priority_score']}/100** ({factors}) · "
                f"healthy backups in dept: {o['healthy_backups']}"
            )
            if o["known_weak_points"]:
                pts = ", ".join(f"{name} ({n})" for name, n in o["known_weak_points"])
                st.caption(
                    f"FDA MAUDE, this device family ({o['maude_report_count']:,} "
                    f"reports): {pts}"
                )
            st.markdown(f"💬 *Suggested copilot question:* “{o['copilot_prompt']}”")

            if decision:
                verb = decision["action"]
                st.info(
                    f"**{verb.capitalize()}** by {decision['actor']} at "
                    f"{decision['timestamp']}"
                    + (f" — {decision['details']}" if decision["details"] else "")
                )
            approve_col, defer_col, _sp = st.columns([1, 1, 3])
            if approve_col.button("✅ Approve", key=f"ap_{o['id']}"):
                audit_record(
                    tech_name, "approved", o["id"], o["serial"],
                    f"{o['failure_mode']} · {o['priority']}",
                )
                st.rerun()
            if defer_col.button("⏸ Defer", key=f"df_{o['id']}"):
                audit_record(
                    tech_name, "deferred", o["id"], o["serial"],
                    f"{o['failure_mode']} · {o['priority']}",
                )
                st.rerun()

with tab_audit:
    st.subheader("Audit trail")
    st.caption(
        "Append-only log of every human decision on a system recommendation. "
        "Nothing executes without a named technician's sign-off."
    )
    log = load_log()
    if log:
        st.dataframe(
            pd.DataFrame(reversed(log)),
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.caption("No decisions recorded yet — approve or defer a work order.")

with tab_copilot:
    from bridge import MANUAL_FOR_DEVICE, ask  # lazy: needs capstone deps

    st.subheader("Ask the service-manual copilot")
    high_risk = fleet[fleet.risk >= 40]
    default_ix = 0
    options = list(fleet["serial"] + " — " + fleet["device_type"])
    if not high_risk.empty:
        default_ix = options.index(
            high_risk.iloc[0]["serial"] + " — " + high_risk.iloc[0]["device_type"]
        )
    pick = st.selectbox("Device to troubleshoot", options, index=default_ix)
    dtype = pick.split(" — ")[1]
    st.caption(f"Grounded in: {MANUAL_FOR_DEVICE[dtype].replace('_', ' ')}")

    key = f"chat_{pick}"
    st.session_state.setdefault(key, [])
    for msg in st.session_state[key]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["text"])
            for fig in msg.get("figures", []):
                st.image(fig["bytes"], caption=fig["caption"], width=420)
            if msg.get("extras"):
                with st.expander(f"📄 Page images from matched sections ({len(msg['extras'])})"):
                    for fig in msg["extras"]:
                        st.image(fig["bytes"], caption=fig["caption"], width=420)

    voice_text = None
    with st.expander("🎤 Ask by voice"):
        st.caption(
            "Your browser will ask for microphone permission. Recording needs "
            "`localhost` or HTTPS — over a plain `http://` network address the "
            "browser blocks it."
        )
        try:
            recording = st.audio_input("Record your question", key="voice_clip")
        except Exception as exc:  # noqa: BLE001 - never take the chat down with it
            recording = None
            st.warning(f"Voice input unavailable ({type(exc).__name__}). Type instead.")
        if recording is not None:
            # Transcribe each clip once; Streamlit reruns on every interaction.
            clip_id = getattr(recording, "file_id", None) or getattr(recording, "size", None)
            if st.session_state.get("last_clip") != clip_id:
                st.session_state.last_clip = clip_id
                from voice import transcribe as stt

                try:
                    with st.spinner("Transcribing…"):
                        recording.seek(0)
                        text, engine = stt(recording.read())
                except Exception as exc:  # noqa: BLE001
                    text, engine = "", ""
                    st.error(f"Transcription failed: {exc}")
                if text:
                    voice_text = text
                    label = "OpenAI Whisper" if engine == "openai" else "on-device Whisper"
                    st.success(f"Heard ({label}): “{text}”")
                else:
                    st.warning("Couldn't make out that recording — try again, or type it.")

    typed = st.chat_input("e.g. No audible alarms — what should I check?")
    if q := (typed or voice_text):
        st.session_state[key].append({"role": "user", "text": q})
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            with st.spinner("Searching the service manual…"):
                answer, figures = ask(dtype, q)
            cited = {int(n) for n in re.findall(r"\[FIGURE (\d+)\]", answer)}
            shown, extras = [], []
            for fig in figures:
                try:
                    img = base64.b64decode(fig["data"])
                except Exception:
                    continue
                fallback = f"page {fig.get('page')}"
                caption = f"Figure {fig.get('ref')} — {fig.get('caption') or fallback}"
                record = {"bytes": img, "caption": caption}
                # Only figures the answer actually cites belong inline; the
                # rest are page crops (often tables) — offer, don't impose.
                (shown if fig.get("ref") in cited else extras).append(record)
            st.markdown(answer)
            for fig in shown[:4]:
                st.image(fig["bytes"], caption=fig["caption"], width=420)
            if extras:
                with st.expander(f"📄 Page images from matched sections ({len(extras)})"):
                    for fig in extras[:4]:
                        st.image(fig["bytes"], caption=fig["caption"], width=420)
        st.session_state[key].append(
            {"role": "assistant", "text": answer, "figures": shown[:4], "extras": extras[:4]}
        )

# ---- Live modes: keep the page moving ----
if live_mode:
    import time

    time.sleep(2.5)  # poll the stream file; mtime change busts the cache
    st.rerun()
elif replay:
    import time

    if st.session_state.replay_now < t_max.to_pydatetime():
        st.session_state.replay_now = min(
            st.session_state.replay_now + timedelta(hours=12), t_max.to_pydatetime()
        )
        time.sleep(1.2)
        st.rerun()
    else:
        st.toast("Replay reached the present.", icon="⏸")
