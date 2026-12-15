"""MedTech Sentinel v2 — multi-signal telemetry dashboard.

Runs on the semi-synthetic telemetry dataset (simulator/out_v2): a trained
model scores P(failure <= 48h) from observable signals; the twin shows
battery / temperature / drift / alarm sparklines, real FDA advisories, and
real GUDID device identity. v1 (alarm-only) is preserved as app_v1.py.

Run (from break_the_barrier/app/):
    ~/.venvs/predmaint/bin/python -m streamlit run ui/app.py
Live feed:
    python simulator/telemetry_producer.py --escalate MON-ICU-0001
"""

from __future__ import annotations

import base64
import json
import re
import sys
from datetime import timedelta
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
from priority import prioritize  # noqa: E402
from risk_v2 import score_fleet_at  # noqa: E402
from work_orders import RISK_THRESHOLD, generate_work_orders_v2  # noqa: E402

SIM = APP_DIR / "simulator" / "out_v2"
LIVE_FILE = SIM / "live_telemetry.jsonl"
METRICS = SIM / "metrics.json"

# Palette (dataviz reference instance, light mode)
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK_MUTED, GRIDLINE = "#898781", "#e1e0d9"
STATUS = {
    "Critical": ("🔴", "#d03b3b"),
    "Serious": ("🟠", "#ec835a"),
    "Warning": ("🟡", "#fab219"),
    "Good": ("🟢", "#0ca30c"),
}
GUDID_CONFIDENT = {"IntelliVue", "Logiq"}  # legacy families predate the UDI rule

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
def load_fleet() -> pd.DataFrame:
    return pd.read_json(SIM / "fleet_v2_enriched.json")


LIVE_TAIL_BYTES = 12 * 1024 * 1024  # only the recent window matters for scoring


def read_live_tail() -> pd.DataFrame:
    """Read just the tail of the live stream file — it grows unbounded while
    the producer runs, and scoring only needs the recent past."""
    import io

    size = LIVE_FILE.stat().st_size
    with LIVE_FILE.open("rb") as f:
        if size > LIVE_TAIL_BYTES:
            f.seek(size - LIVE_TAIL_BYTES)
            f.readline()  # drop the partial first line
        data = f.read()
    return pd.read_json(io.BytesIO(data), lines=True)


@st.cache_data
def load_telemetry(live_stamp: float = 0.0) -> pd.DataFrame:
    df = pd.read_parquet(SIM / "telemetry.parquet")
    if LIVE_FILE.exists():
        live = read_live_tail()
        if not live.empty:
            live["timestamp"] = pd.to_datetime(live["timestamp"])
            df = pd.concat([df, live], ignore_index=True)
            df = df.sort_values(["device_id", "timestamp"])
            # live messages carry no backup_devices; carry the last batch value
            df["backup_devices"] = df.groupby("device_id").backup_devices.ffill()
    return df


@st.cache_data
def scored_at(now_iso: str, live_stamp: float) -> pd.DataFrame:
    tele = load_telemetry(live_stamp)
    snap = score_fleet_at(tele, pd.Timestamp(now_iso))
    fleet = load_fleet()
    merged = snap.merge(
        fleet[
            ["device_id", "manual_family", "location", "age_years",
             "last_pm_date", "pm_interval_days"]
        ],
        on="device_id",
        how="left",
    )
    merged["status"] = merged["risk"].map(status_of)
    merged["Status"] = merged["status"].map(lambda s: f"{STATUS[s][0]} {s}")
    return merged.sort_values("risk", ascending=False)


@st.cache_data
def maude_stats() -> dict:
    p = APP_DIR / "data" / "maude_stats.json"
    return json.loads(p.read_text()) if p.exists() else {}


live_stamp = LIVE_FILE.stat().st_mtime if LIVE_FILE.exists() else 0.0
tele_bounds = load_telemetry(live_stamp)
t_min, t_max = tele_bounds.timestamp.min(), tele_bounds.timestamp.max()

st.title("🩺 MedTech Sentinel")
st.caption(
    "Predictive maintenance for hospital biomedical equipment — semi-synthetic "
    "telemetry (simulated fleet, real FDA + manual intelligence)"
)

slider_col, play_col = st.columns([4, 1])
with slider_col:
    now = st.slider(
        "Fleet view at",
        min_value=(t_min + timedelta(days=4)).to_pydatetime(),
        max_value=t_max.to_pydatetime(),
        value=t_max.to_pydatetime(),
        step=timedelta(hours=12),
        format="MMM D, HH:mm",
    )
with play_col:
    st.write("")
    live_mode = st.toggle(
        "🔴 Live feed",
        help="Follow the streaming telemetry (run simulator/telemetry_producer.py).",
    )
    replay = st.toggle("▶ Live replay", disabled=live_mode)
if live_mode:
    now = t_max.to_pydatetime()
    st.caption(
        f"🔴 **LIVE** — fleet as of **{now:%b %d, %H:%M}**"
        + ("" if LIVE_FILE.exists() else " · *start simulator/telemetry_producer.py*")
    )
elif replay:
    if "replay_now" not in st.session_state:
        st.session_state.replay_now = now
    now = min(st.session_state.replay_now, t_max.to_pydatetime())
    st.caption(f"⏵ Replaying — fleet as of **{now:%b %d, %H:%M}**")
else:
    st.session_state.pop("replay_now", None)

fleet = scored_at(pd.Timestamp(now).isoformat(), live_stamp)
telemetry = load_telemetry(live_stamp)

rows = fleet.rename(columns={"device_id": "serial"}).assign(
    utilization_hours_per_day=lambda d: (d.utilization * 24).round(1)
).to_dict("records")
prioritized = prioritize(rows)
for r in prioritized:
    r["device_id"] = r["serial"]
orders = generate_work_orders_v2(prioritized, pd.Timestamp(now))
decisions = latest_decisions()

with st.sidebar:
    st.header("Technician")
    tech_name = st.text_input("Signed in as", value="Tech-1")
    st.header("Downtime economics")
    hours_saved = st.number_input(
        "Unplanned downtime hours avoided per caught failure",
        min_value=1, max_value=72, value=20,
    )
    if METRICS.exists():
        m = json.loads(METRICS.read_text())
        st.header("Model card")
        st.caption(
            f"P(failure ≤ 48h), gradient boosting on observable signals only. "
            f"Held-out devices + held-out time: **AUC {m['auc']} · PR-AUC "
            f"{m['pr_auc']}**. Labels derive from the simulator's hidden fault "
            f"process, never from this model. See data/PROVENANCE.md."
        )

DEPT_COST = {"OR": 2000, "ICU": 500, "ED": 400, "NICU": 500,
             "Telemetry": 150, "Med-Surg": 150, "Radiology": 350}
avoided = sum(DEPT_COST.get(o["department"], 150) * hours_saved for o in orders)

in_maint: set = st.session_state.setdefault("in_maint", set())

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Devices monitored", len(fleet), help="Devices streaming telemetry into the system.")
c2.metric(
    "Devices flagged", int((fleet.risk >= RISK_THRESHOLD).sum()),
    help=f"Devices whose predicted failure probability is ≥ {RISK_THRESHOLD}%.",
)
c3.metric("Open work orders", len(orders), help="Auto-drafted recommendations awaiting a technician's decision.")
c4.metric("Highest P(fail 48h)", f"{fleet.p_fail_48h.max():.0%}",
          help="The most at-risk device's probability of failing within 48 hours.")
c5.metric("Projected avoided downtime cost", f"${avoided:,.0f}",
          help="If flagged failures are fixed on schedule instead of after breakdown. Assumptions editable in the sidebar.")

main_col, chat_col = st.columns([2.5, 1.15], gap="medium")
with main_col:
    with st.expander("❓ New here? How to read this dashboard"):
        st.markdown(
            "- **Every device streams telemetry** (battery, temperature, alarms…). "
            "A trained model turns it into **P(failure ≤ 48h)** — the chance the "
            "device fails in the next two days.\n"
            "- **Fleet risk** ranks all devices; click one to open its **digital "
            "twin** (signals, maintenance history, live FDA recalls).\n"
            "- **Floor map** shows where devices are — pulsing dots need attention.\n"
            "- **Work orders** are auto-drafted for high-risk devices, ranked by "
            "clinical priority. A technician must **approve** each one — nothing "
            "is automatic. Decisions land in the **Audit trail**.\n"
            "- **Impact** compares this predictive approach against "
            "fix-it-when-it-breaks, measured on held-out data.\n"
            "- The **copilot** (right) answers repair questions from the device's "
            "own service manual — cited pages and diagrams.\n"
            "- *Data honesty: the hospital fleet is simulated; the FDA data, "
            "recalls, device identities, and manuals are real. See "
            "data/PROVENANCE.md.*"
        )
    tab_fleet, tab_map, tab_orders, tab_audit, tab_impact = st.tabs(
        ["Fleet risk", "Floor map", "Work orders", "Audit trail", "Impact"]
    )


def spark(df: pd.DataFrame, col: str, title: str, color: str, kind: str = "line"):
    base = alt.Chart(df).encode(
        x=alt.X("timestamp:T", title=None, axis=alt.Axis(grid=False, labelColor=INK_MUTED, format="%b %d")),
        tooltip=[alt.Tooltip("timestamp:T", format="%b %d %H:%M"), alt.Tooltip(f"{col}:Q", title=title)],
    )
    if kind == "bar":
        mark = base.mark_bar(width=2, color=color)
    else:
        mark = base.mark_line(color=color, strokeWidth=2)
    return mark.encode(
        y=alt.Y(f"{col}:Q", title=title,
                axis=alt.Axis(gridColor=GRIDLINE, labelColor=INK_MUTED, titleColor=INK_MUTED))
    ).properties(height=110)


with tab_fleet:
    left, right = st.columns([1.05, 1])
    with left:
        st.subheader("Risk-ranked fleet")
        fleet_view = fleet.copy()
        fleet_view.loc[fleet_view.device_id.isin(in_maint), "Status"] = "🔧 Scheduled"
        table = fleet_view[
            ["Status", "risk", "device_id", "device_type", "department", "suspected_mode"]
        ].rename(columns={
            "risk": "Risk", "device_id": "Device ID",
            "device_type": "Device", "department": "Dept", "suspected_mode": "Suspected mode",
        })
        st.dataframe(
            table, hide_index=True, height=460,
            column_config={"Risk": st.column_config.ProgressColumn(
                "P(fail 48h)", min_value=0, max_value=100, format="%d%%")},
        )
    with right:
        st.subheader("Device digital twin")
        options = (fleet.device_id + " — " + fleet.device_type).tolist()
        pick = st.selectbox("Device", options, label_visibility="collapsed")
        did = pick.split(" — ")[0]
        row = fleet[fleet.device_id == did].iloc[0]
        pri = next(p for p in prioritized if p["serial"] == did)
        icon, _ = STATUS[row["status"]]

        identity = ""
        if row.manual_family in GUDID_CONFIDENT:
            try:
                from gudid_live import get_identity

                rec = (get_identity(row.manual_family).get("records") or [{}])[0]
                if rec.get("udi_di"):
                    identity = (
                        f"  \n🏷 GUDID: {rec['company']} · UDI-DI `{rec['udi_di']}` *(real)*"
                    )
            except Exception:
                pass

        st.markdown(
            f"**{row.device_type}** · {row.manual_family} family · "
            f"age {row.age_years:.0f}y{identity}  \n"
            f"📍 {row.location} ({row.department}) · last PM {row.last_pm_date}  \n"
            f"{icon} **{row['status']}** — P(failure ≤ 48h) **{row.p_fail_48h:.0%}** · "
            f"priority **{pri['priority']}/100** · healthy backups: {pri['healthy_backups']}  \n"
            f"Suspected mode: **{row.suspected_mode}**"
        )

        hist = telemetry[
            (telemetry.device_id == did)
            & (telemetry.timestamp <= now)
            & (telemetry.timestamp > pd.Timestamp(now) - timedelta(days=14))
        ]
        s1, s2 = st.columns(2)
        s1.altair_chart(spark(hist, "battery_health", "Battery %", BLUE), use_container_width=True)
        s2.altair_chart(spark(hist, "temperature", "Temp °C", ORANGE), use_container_width=True)
        s3, s4 = st.columns(2)
        s3.altair_chart(spark(hist, "calibration_drift", "Calib. drift", AQUA), use_container_width=True)
        s4.altair_chart(
            spark(hist, "alarm_count_1h", "Alarms /h", YELLOW, kind="bar"),
            use_container_width=True,
        )

        with st.expander("🔧 Maintenance history (simulated CMMS)"):
            fl = load_fleet()
            h = fl[fl.device_id == did].iloc[0].maintenance_history
            if h:
                st.dataframe(pd.DataFrame(h), hide_index=True, use_container_width=True)
            else:
                st.caption("No recorded maintenance events.")

        with st.expander("🛡 FDA advisories — live openFDA recall data"):
            from fda_live import get_recalls

            @st.cache_data(ttl=3600, show_spinner=False)
            def _recalls(family: str) -> dict:
                return get_recalls(family)

            recalls = _recalls(row.manual_family).get("recalls", [])
            if recalls:
                n_open = sum(1 for r in recalls if r["status"].lower().startswith("open"))
                st.markdown(f"**{n_open} open recall(s)** among the {len(recalls)} most recent:")
                for r in recalls[:4]:
                    badge = "🟠" if r["status"].lower().startswith("open") else "⚪"
                    st.markdown(
                        f"{badge} **{r['date']}** · {r['status']} — {r['product']}  \n"
                        f"<small>{r['reason'][:220]}…</small>",
                        unsafe_allow_html=True,
                    )
            else:
                st.caption("No recent FDA recalls found for this device family.")

        fam_stats = maude_stats().get(row.manual_family, {})
        if fam_stats.get("problems"):
            st.markdown(
                f"**Known weak points** — {fam_stats['total']:,} FDA MAUDE reports"
            )
            weak = pd.DataFrame(fam_stats["problems"], columns=["Problem", "Reports"])
            st.altair_chart(
                alt.Chart(weak)
                .mark_bar(height=14, cornerRadiusEnd=4)
                .encode(
                    x=alt.X("Reports:Q", axis=alt.Axis(gridColor=GRIDLINE, labelColor=INK_MUTED)),
                    y=alt.Y("Problem:N", sort="-x", title=None,
                            axis=alt.Axis(labelColor=INK_MUTED, labelLimit=220)),
                    color=alt.value(BLUE),
                    tooltip=["Problem:N", "Reports:Q"],
                )
                .properties(height=28 * len(weak)),
                use_container_width=True,
            )


def floor_map_html(fleet_df: pd.DataFrame) -> str:
    width, row_h, left, right_pad = 900, 58, 70, 30
    floors = [5, 4, 3, 2, 1]
    height = row_h * len(floors) + 60
    x_span = width - left - right_pad
    dots, seen = [], {}
    for _, d in fleet_df.iterrows():
        loc = d.get("location") or ""
        try:
            floor = int(loc.split("Floor ")[1].split(" ")[0])
            room = int(loc[-2:])
        except (IndexError, ValueError):
            floor, room = 1, 1
        j = seen.get((floor, room), 0)
        seen[(floor, room)] = j + 1
        x = left + (room - 1) / 39 * x_span + (j % 3) * 9
        y = 30 + (5 - floor) * row_h + row_h / 2 + (j // 3) * 9
        color = STATUS[d["status"]][1]
        halo = (
            f'<circle class="halo" cx="{x:.0f}" cy="{y:.0f}" r="7" fill="none" '
            f'stroke="{color}" stroke-width="2"/>'
            if d["status"] in ("Critical", "Serious")
            else ""
        )
        title = (
            f"{d['device_id']} · {d['device_type']} · {d['department']} · "
            f"P(fail 48h) {d['risk']}%"
        )
        dots.append(
            f'<g>{halo}<circle cx="{x:.0f}" cy="{y:.0f}" r="7" fill="{color}" '
            f'stroke="#fcfcfb" stroke-width="1.5"/><title>{title}</title></g>'
        )
    floor_rows = "".join(
        f'<line x1="{left - 10}" y1="{30 + (5 - f) * row_h + row_h}" '
        f'x2="{width - right_pad}" y2="{30 + (5 - f) * row_h + row_h}" '
        f'stroke="#e1e0d9" stroke-width="1"/>'
        f'<text x="10" y="{30 + (5 - f) * row_h + row_h / 2 + 5}" font-size="13" '
        f'fill="#898781">Floor {f}</text>'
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
  @keyframes ping {{ 0% {{transform: scale(1); opacity:.9;}}
    80% {{transform: scale(2.6); opacity:0;}} 100% {{transform: scale(2.6); opacity:0;}} }}
</style>
<svg viewBox="0 0 {width} {height}" style="width:100%;background:#fcfcfb;
     border:1px solid #e1e0d9;border-radius:8px;">
  <text x="10" y="18" font-size="13" fill="#52514e">Building A — rooms left to right; hover a device for details</text>
  {floor_rows}{"".join(dots)}{legend}
</svg></div>"""


with tab_map:
    st.subheader("Live fleet floor map")
    st.caption("Pulsing devices are at serious or critical risk. Hover any dot for details.")
    import streamlit.components.v1 as components

    components.html(floor_map_html(fleet), height=420)

FACTOR_LABELS = {
    "failure": "failure probability", "criticality": "clinical criticality",
    "demand": "patient demand", "backup": "backup scarcity",
}

with tab_orders:
    st.subheader("Recommended work orders — awaiting technician authorization")
    st.caption(
        "The system only recommends. A technician approves or defers every order; "
        "every decision is logged to the audit trail."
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
            factors = " · ".join(
                f"{FACTOR_LABELS[k]} {v:.0%}" for k, v in o["priority_factors"].items()
            )
            st.markdown(
                f"P(failure ≤ 48h) **{o['p_fail_48h']:.0%}** · suspected mode: "
                f"**{o['failure_mode']}**  \n"
                f"Priority **{o['priority_score']}/100** ({factors}) · healthy "
                f"backups in dept: {o['healthy_backups']}"
            )
            if o["known_weak_points"]:
                pts = ", ".join(f"{n} ({c})" for n, c in o["known_weak_points"])
                st.caption(
                    f"FDA MAUDE, this device family ({o['maude_report_count']:,} reports): {pts}"
                )
            st.markdown(f"💬 *Suggested copilot question:* “{o['copilot_prompt']}”")
            if decision:
                st.info(
                    f"**{decision['action'].capitalize()}** by {decision['actor']} at "
                    f"{decision['timestamp']}"
                    + (f" — {decision['details']}" if decision["details"] else "")
                )
            ac, dc, cc, _ = st.columns([1, 1, 1.4, 1.6])
            if ac.button("✅ Approve", key=f"ap_{o['id']}"):
                audit_record(tech_name, "approved", o["id"], o["serial"],
                             f"{o['failure_mode']} · {o['priority']}")
                in_maint.add(o["serial"])
                st.rerun()
            if dc.button("⏸ Defer", key=f"df_{o['id']}"):
                audit_record(tech_name, "deferred", o["id"], o["serial"],
                             f"{o['failure_mode']} · {o['priority']}")
                in_maint.discard(o["serial"])
                st.rerun()
            if cc.button("💬 Ask copilot", key=f"cp_{o['id']}"):
                opt = f"{o['serial']} — {o['device_type']}"
                st.session_state["copilot_device"] = opt
                st.session_state["copilot_prefill"] = o["copilot_prompt"]
                st.rerun()
            if o["serial"] in in_maint:
                st.success("🔧 Approved — device scheduled for maintenance.")

with tab_audit:
    st.subheader("Audit trail")
    st.caption(
        "Append-only log of every human decision on a system recommendation. "
        "Nothing executes without a named technician's sign-off."
    )
    log = load_log()
    if log:
        st.dataframe(pd.DataFrame(reversed(log)), hide_index=True, use_container_width=True)
    else:
        st.caption("No decisions recorded yet — approve or defer a work order.")

with tab_impact:
    st.subheader("Reactive vs predictive — measured, not asserted")
    impact_path = SIM / "impact.json"
    if not impact_path.exists():
        st.caption("Run `python models/impact_eval.py` to generate the comparison.")
    else:
        imp = json.loads(impact_path.read_text())
        st.caption(
            f"Evaluated on **{imp['slice']}** — devices and time period the "
            f"model never saw in training. Alert threshold "
            f"{imp['chosen_threshold']:.0%}. Median lead time is capped by the "
            f"48-hour prediction horizon."
        )
        rc, pc = st.columns(2)
        with rc:
            st.markdown("##### 🔴 Reactive (run to failure)")
            st.metric("Unplanned failures", imp["reactive"]["failures"])
            st.metric("Unplanned downtime", f"{imp['reactive']['unplanned_downtime_hours']:.0f} h")
            st.metric("Avg downtime per failure", f"{imp['reactive']['mean_downtime_per_failure_h']:.1f} h")
        with pc:
            st.markdown("##### 🟢 Predictive (this system)")
            p = imp["predictive"]
            st.metric(
                "Failures caught early",
                f"{p['failures_caught_early']}/{imp['reactive']['failures']}",
                delta=f"{p['recall']:.0%} recall",
            )
            st.metric(
                "Total downtime", f"{p['downtime_hours']:.0f} h",
                delta=f"−{p['downtime_avoided_hours']:.0f} h avoided",
                delta_color="inverse",
            )
            st.metric(
                "Alert workload", f"{p['alerts_per_day']} device-alerts/day",
                delta=f"median lead {p['median_lead_hours']:.0f} h",
            )
        st.markdown("##### Operating points")
        st.dataframe(
            pd.DataFrame(imp["operating_points"]).rename(columns={
                "threshold": "Alert threshold", "alerts_per_day": "Alerts/day",
                "events": "Failures", "caught": "Caught",
                "recall": "Recall", "median_lead_hours": "Median lead (h)",
            }),
            hide_index=True, use_container_width=True,
        )
        st.caption(
            "Method: a failure counts as *caught* when an alert fired within the "
            "48h before it. A caught failure's unplanned repair "
            f"({imp['reactive']['mean_downtime_per_failure_h']:.1f} h avg) is replaced by a "
            f"{imp['predictive']['planned_service_hours_per_catch']:.0f} h planned service window. "
            "All numbers from the held-out slice; see data/PROVENANCE.md."
        )

with chat_col:
    from bridge import MANUAL_FOR_FAMILY, ask_family

    st.markdown("#### 💬 Troubleshooting copilot")
    options = (fleet.device_id + " — " + fleet.device_type).tolist()
    # follow the twin's selection by default
    default_ix = options.index(pick) if pick in options else 0
    cpick = st.selectbox(
        "Device", options, index=default_ix, key="copilot_device",
        label_visibility="collapsed",
    )
    cdid = cpick.split(" — ")[0]
    family = fleet[fleet.device_id == cdid].iloc[0].manual_family
    st.caption(f"Grounded in: {MANUAL_FOR_FAMILY[family].replace('_', ' ')}")

    key = f"chat_{cdid}"
    st.session_state.setdefault(key, [])
    history = st.container(height=380)
    with history:
        if not st.session_state[key]:
            st.caption(
                "Ask anything about this device — answers come from its "
                "service manual, with cited pages and diagrams."
            )
        for msg in st.session_state[key]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["text"])
                for fig in msg.get("figures", []):
                    st.image(fig["bytes"], caption=fig["caption"], width=280)
                if msg.get("extras"):
                    with st.expander(f"📄 Page images ({len(msg['extras'])})"):
                        for fig in msg["extras"]:
                            st.image(fig["bytes"], caption=fig["caption"], width=280)

    voice_text = None
    with st.expander("🎤 Ask by voice"):
        st.caption("Needs `localhost` or HTTPS for microphone access.")
        try:
            recording = st.audio_input("Record your question", key="voice_clip")
        except Exception as exc:  # noqa: BLE001
            recording = None
            st.warning(f"Voice input unavailable ({type(exc).__name__}). Type instead.")
        if recording is not None:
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

    typed = st.chat_input("Ask about this device…")
    prefill = st.session_state.pop("copilot_prefill", None)
    if q := (typed or voice_text or prefill):
        st.session_state[key].append({"role": "user", "text": q})
        with history:
            with st.chat_message("user"):
                st.markdown(q)
            with st.chat_message("assistant"):
                with st.spinner("Searching the service manual…"):
                    answer, figures = ask_family(family, q)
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
                    (shown if fig.get("ref") in cited else extras).append(record)
                st.markdown(answer)
                for fig in shown[:4]:
                    st.image(fig["bytes"], caption=fig["caption"], width=280)
                if extras:
                    with st.expander(f"📄 Page images ({len(extras)})"):
                        for fig in extras[:4]:
                            st.image(fig["bytes"], caption=fig["caption"], width=280)
        st.session_state[key].append(
            {"role": "assistant", "text": answer, "figures": shown[:4], "extras": extras[:4]}
        )

# ---- keep the page moving ----
if live_mode:
    import time

    time.sleep(2.5)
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
