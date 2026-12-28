"""MediLogix Care Desk: Streamlit front end for the MediLogix backend.

Run the backend first:   uvicorn app.main:app --reload
Then the UI:             streamlit run streamlit_app.py

Needs:  pip install streamlit httpx pandas
The UI only talks to the FastAPI backend (default http://127.0.0.1:8000), so it needs no database access.
"""

import os

import httpx
import pandas as pd
import streamlit as st

API_URL = os.getenv("MEDILOGIX_API", "http://127.0.0.1:8000")

st.set_page_config(page_title="MediLogix Care Desk", page_icon="💊", layout="wide")

# ------------------------------------------------------------------ styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.block-container { padding-top: 1.6rem; max-width: 1250px; }
#MainMenu, footer { visibility: hidden; }

.hero {
  background: linear-gradient(120deg, #0f766e 0%, #0e9aa7 55%, #3b82f6 100%);
  border-radius: 22px; padding: 2rem 2.2rem; color: #fff; margin-bottom: 1.4rem;
  box-shadow: 0 14px 34px rgba(14,154,167,.28); position: relative; overflow: hidden;
}
.hero:after { content:""; position:absolute; right:-60px; top:-60px; width:260px; height:260px;
  background: rgba(255,255,255,.10); border-radius:50%; }
.hero h1 { margin:0; font-size: 2.1rem; font-weight: 800; letter-spacing:-.5px; }
.hero p { margin:.45rem 0 0; font-size:1.02rem; opacity:.92; max-width: 640px; }
.badge { display:inline-block; background:rgba(255,255,255,.18); border:1px solid rgba(255,255,255,.35);
  padding:.2rem .7rem; border-radius:99px; font-size:.78rem; font-weight:600; margin-bottom:.7rem; }

.kpi { background:#fff; border:1px solid #e6edf3; border-radius:18px; padding:1.1rem 1.25rem;
  box-shadow:0 4px 16px rgba(15,23,42,.05); height:100%; }
.kpi .label { color:#64748b; font-size:.8rem; font-weight:600; text-transform:uppercase; letter-spacing:.6px; }
.kpi .value { color:#0f172a; font-size:1.9rem; font-weight:800; margin-top:.15rem; }
.kpi .sub { color:#94a3b8; font-size:.8rem; }

.card { background:#fff; border:1px solid #e6edf3; border-radius:18px; padding:1.2rem 1.4rem;
  box-shadow:0 4px 16px rgba(15,23,42,.05); margin-bottom:1rem; }
.card h4 { margin:0 0 .5rem; color:#0f172a; }
.pill { display:inline-block; padding:.18rem .65rem; border-radius:99px; font-size:.75rem; font-weight:700; }
.p-placed{background:#e0f2fe;color:#0369a1}.p-shipped{background:#fef3c7;color:#b45309}
.p-delivered{background:#dcfce7;color:#15803d}.p-cancelled{background:#fee2e2;color:#b91c1c}
.p-unknown{background:#ede9fe;color:#6d28d9}.p-open{background:#fee2e2;color:#b91c1c}
.p-pending{background:#fef3c7;color:#b45309}.p-resolved{background:#dcfce7;color:#15803d}
.p-closed{background:#e2e8f0;color:#475569}
.kv { display:flex; justify-content:space-between; padding:.35rem 0; border-bottom:1px dashed #e8eef4; font-size:.92rem; }
.kv span:first-child { color:#64748b; } .kv span:last-child { color:#0f172a; font-weight:600; }
.msgbox { background:#f8fafc; border-left:4px solid #0e9aa7; padding:.8rem 1rem; border-radius:8px; color:#334155; }

section[data-testid="stSidebar"] { background: linear-gradient(180deg,#0b3b44 0%,#0f172a 100%); }
section[data-testid="stSidebar"] * { color:#e2e8f0 !important; }
.stButton>button { border-radius:12px; font-weight:600; border:1px solid #cbd5e1; }
.stButton>button[kind="primary"] { background:linear-gradient(120deg,#0f766e,#0e9aa7); border:none; color:#fff; }
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ API helpers
def call(method: str, path: str, timeout: float = 30, **kw):
    """Returns (data, error_message). Never raises, so the UI can show friendly errors."""
    try:
        r = httpx.request(method, f"{API_URL}{path}", timeout=timeout, **kw)
    except httpx.ConnectError:
        return None, f"Can't reach the backend at {API_URL}. Is `uvicorn app.main:app` running?"
    except httpx.TimeoutException:
        return None, "The request timed out. The local model may still be thinking; try again."
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except Exception:
            detail = r.text
        return None, str(detail)
    return r.json(), None


@st.cache_data(ttl=30, show_spinner=False)
def get(path: str, params: tuple = ()):
    return call("GET", path, params=dict(params))


def pill(text: str) -> str:
    t = (text or "unknown").lower()
    return f'<span class="pill p-{t}">{t.title()}</span>'


def kpi(label: str, value: str, sub: str = ""):
    st.markdown(f'<div class="kpi"><div class="label">{label}</div><div class="value">{value}</div>'
                f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def kv(rows: dict):
    html = "".join(f'<div class="kv"><span>{k}</span><span>{v if v not in (None, "") else "—"}</span></div>'
                   for k, v in rows.items())
    st.markdown(f'<div class="card">{html}</div>', unsafe_allow_html=True)


def inr(x) -> str:
    try:
        return f"₹{float(x):,.0f}"
    except (TypeError, ValueError):
        return "—"


def hero(title: str, text: str, badge: str = "MediLogix Care Desk"):
    st.markdown(f'<div class="hero"><span class="badge">💊 {badge}</span><h1>{title}</h1><p>{text}</p></div>',
                unsafe_allow_html=True)


def show_error(err):
    if err:
        st.error(err)
        return True
    return False


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("## 💊 MediLogix")
    st.caption("Customer support, made calm.")
    page = st.radio("Navigate", ["🏠 Overview", "🤖 Ask the Assistant", "📦 Orders",
                                 "🎫 Tickets", "✍️ Draft Review", "📖 Procedures (SOP)"],
                    label_visibility="collapsed")
    st.divider()
    health, herr = call("GET", "/health", timeout=5)
    if herr:
        st.error("Backend offline")
    else:
        st.success(f"Backend online · {health['orders_in_db']:,} orders")
    st.caption("Runs on a local model. No data leaves this machine.")


# ------------------------------------------------------------------ pages
def page_overview():
    hero("Every order. Every customer. One clear view.",
         "Track shipments, resolve tickets faster and get instant answers from your support assistant, "
         "all running privately on your own laptop.")

    stats, err = get("/stats/orders-by-status")
    if show_error(err):
        return
    df = pd.DataFrame(stats)
    df["orders"] = pd.to_numeric(df["orders"])
    df["value_inr"] = pd.to_numeric(df["value_inr"])
    total = int(df["orders"].sum())
    delivered = int(df.loc[df["status"] == "delivered", "orders"].sum())
    open_tix, _ = get("/tickets", (("status", "open"), ("limit", 1)))

    c1, c2, c3, c4 = st.columns(4)
    with c1: kpi("Total orders", f"{total:,}", "all time")
    with c2: kpi("Order value", inr(df["value_inr"].sum()), "across all statuses")
    with c3: kpi("Delivered", f"{delivered / total:.0%}" if total else "—", f"{delivered:,} orders")
    with c4: kpi("Open tickets", f"{open_tix['total']:,}" if open_tix else "—", "waiting for a reply")

    st.write("")
    left, right = st.columns([1.1, 1])
    with left:
        st.markdown("#### Orders by status")
        st.bar_chart(df.set_index("status")["orders"], color="#0e9aa7", height=300)
    with right:
        st.markdown("#### Value by status (₹)")
        st.bar_chart(df.set_index("status")["value_inr"], color="#3b82f6", height=300)

    times, terr = get("/stats/support-times")
    if not terr and times:
        st.markdown("#### Support speed by year")
        t = pd.DataFrame(times)
        for col in ("avg_first_response_hours", "median_first_response_hours", "avg_hours_to_close"):
            t[col] = pd.to_numeric(t[col])
        a, b = st.columns(2)
        with a:
            st.caption("Median first response (hours)")
            st.bar_chart(t.set_index("year")["median_first_response_hours"], color="#0f766e", height=220)
        with b:
            st.caption("Average hours to close")
            st.bar_chart(t.set_index("year")["avg_hours_to_close"], color="#f59e0b", height=220)

    dq, derr = get("/stats/data-quality")
    if not derr and dq:
        with st.expander("🔎 Data quality checks"):
            q1, q2, q3 = st.columns(3)
            q1.metric("Orders with unknown customer", f"{dq['orders_with_unknown_customer']:,}")
            q2.metric("Orders with status code 7", f"{dq['orders_with_unexplained_status']:,}")
            q3.metric("Shipped, no dispatch date", f"{dq['shipped_without_dispatch_date']:,}")


SUGGESTIONS = [
    "What is the status of order ML-100002?",
    "How many orders are in each status?",
    "Show 5 open refund tickets",
    "What is the refund window?",
]


def page_assistant():
    hero("Ask anything about your orders",
         "Type a question in plain English. The assistant looks up real data and cites the procedures manual.",
         "AI Assistant")
    if "chat" not in st.session_state:
        st.session_state.chat = []

    cols = st.columns(len(SUGGESTIONS))
    clicked = None
    for col, s in zip(cols, SUGGESTIONS):
        if col.button(s, use_container_width=True):
            clicked = s

    for m in st.session_state.chat:
        with st.chat_message(m["role"], avatar="🧑‍💼" if m["role"] == "user" else "💊"):
            st.markdown(m["content"])
            if m.get("steps"):
                with st.expander(f"How I found this ({len(m['steps'])} step{'s' if len(m['steps']) != 1 else ''})"):
                    for s in m["steps"]:
                        st.code(f"{s['tool']}({s['arguments']})", language="python")
                        st.caption(s["result_preview"])

    question = st.chat_input("e.g. Which orders from customer C00123 are still shipped?") or clicked
    if question:
        st.session_state.chat.append({"role": "user", "content": question})
        with st.chat_message("user", avatar="🧑‍💼"):
            st.markdown(question)
        with st.chat_message("assistant", avatar="💊"):
            with st.spinner("Looking that up..."):
                data, err = call("POST", "/agent/ask", timeout=200, json={"question": question})
            if err:
                st.error(err)
                st.session_state.chat.append({"role": "assistant", "content": f"⚠️ {err}"})
            else:
                st.markdown(data["answer"] or "_No answer returned._")
                st.session_state.chat.append({"role": "assistant", "content": data["answer"] or "_No answer._",
                                              "steps": data.get("steps")})
        st.rerun() if False else None

    if st.session_state.chat and st.button("🧹 Clear conversation"):
        st.session_state.chat = []
        st.rerun()


def page_orders():
    hero("Orders", "Look up a single order or browse and filter the full list.", "Orders")
    tab1, tab2 = st.tabs(["🔍 Find an order", "📋 Browse orders"])

    with tab1:
        oid = st.text_input("Order ID", placeholder="100002, ML-100002 or #100002")
        if oid:
            o, err = get(f"/orders/{oid.strip().lstrip('#')}")
            if not show_error(err):
                st.markdown(f"### Order {o['order_id']} &nbsp; {pill(o['status'])}", unsafe_allow_html=True)
                a, b = st.columns(2)
                with a:
                    kv({"Amount": inr(o["amount_inr"]), "Warehouse": o["warehouse"],
                        "Ordered": str(o["ordered_at"])[:16].replace("T", " "),
                        "Dispatched": str(o["dispatched_at"] or "")[:16].replace("T", " ")})
                with b:
                    kv({"Customer": o.get("customer_name") or "Unknown customer",
                        "Customer ID": o["customer_id"], "City": o.get("customer_city"),
                        "Remark": o.get("remark")})
                if o["status"] == "unknown":
                    st.warning("Status code 7: nobody at MediLogix can explain this status yet.")

    with tab2:
        f1, f2, f3, f4 = st.columns(4)
        status = f1.selectbox("Status", ["any", "placed", "shipped", "delivered", "cancelled", "unknown"])
        cust = f2.text_input("Customer ID", placeholder="C00123")
        d1 = f3.date_input("From", value=None)
        d2 = f4.date_input("To", value=None)
        limit = st.slider("Rows", 10, 200, 50, step=10)
        params = [("limit", limit)]
        if status != "any": params.append(("status", status))
        if cust: params.append(("customer_id", cust.strip()))
        if d1: params.append(("from_date", str(d1)))
        if d2: params.append(("to_date", str(d2)))
        data, err = get("/orders", tuple(params))
        if not show_error(err):
            st.caption(f"{data['total']:,} matching orders · showing {len(data['items'])}")
            df = pd.DataFrame(data["items"])
            if df.empty:
                st.info("No orders match these filters.")
            else:
                df = df[["order_id", "status", "amount_inr", "warehouse", "ordered_at", "customer_id", "customer_name"]]
                df["amount_inr"] = pd.to_numeric(df["amount_inr"])
                st.dataframe(df, use_container_width=True, hide_index=True, height=420,
                             column_config={"amount_inr": st.column_config.NumberColumn("Amount (₹)", format="₹%d")})


def page_tickets():
    hero("Support tickets", "See what customers are asking and let the assistant draft a reply for you to review.",
         "Tickets")
    f1, f2, f3 = st.columns(3)
    cat = f1.selectbox("Category", ["any", "shipment_status", "delivery_delay", "refund", "damaged_goods",
                                    "wrong_item", "invoice", "complaint", "other"])
    stat = f2.selectbox("Status", ["any", "open", "pending", "resolved", "closed"])
    cust = f3.text_input("Customer ID", placeholder="C00123")
    params = [("limit", 25)]
    if cat != "any": params.append(("category", cat))
    if stat != "any": params.append(("status", stat))
    if cust: params.append(("customer_id", cust.strip()))
    data, err = get("/tickets", tuple(params))
    if show_error(err):
        return
    items = data["items"]
    st.caption(f"{data['total']:,} tickets · showing the newest {len(items)}")
    if not items:
        st.info("No tickets match these filters.")
        return

    left, right = st.columns([1, 1.25])
    with left:
        labels = {t["ticket_id"]: f"{t['ticket_id']} · {t['category']} · {t['status']}" for t in items}
        chosen = st.radio("Tickets", list(labels), format_func=labels.get, label_visibility="collapsed")
    with right:
        d, err = get(f"/tickets/{chosen}")
        if show_error(err):
            return
        t, order = d["ticket"], d["order"]
        st.markdown(f"### {t['subject']}")
        st.markdown(f"{pill(t['status'])} &nbsp; <span class='pill p-closed'>{t['category']}</span> &nbsp; "
                    f"<span style='color:#64748b;font-size:.85rem'>via {t['channel']}</span>",
                    unsafe_allow_html=True)
        st.markdown(f'<div class="msgbox">{t["body"]}</div>', unsafe_allow_html=True)
        if t.get("mentions_patient"):
            st.warning("This ticket mentions a patient. Handle with care.")
        if order:
            st.markdown(f"**Linked order {order['order_id']}** &nbsp; {pill(order['status'])} · "
                        f"{inr(order['amount_inr'])} · {order['warehouse']}", unsafe_allow_html=True)
        if d["customer"]:
            st.caption(f"Customer: {d['customer']['name']} ({d['customer']['type']}, {d['customer']['city']})")
        st.write("")
        if st.button("✨ Draft a reply", type="primary", key=f"draft_{chosen}"):
            with st.spinner("Writing a draft..."):
                res, derr = call("POST", f"/tickets/{chosen}/draft", timeout=200)
            if not show_error(derr):
                st.success(f"Draft #{res['draft_id']} saved for review. Nothing was sent.")
                if res.get("review_flags"):
                    st.warning("Review flags: " + ", ".join(res["review_flags"]))
                st.text_area("Draft", res["draft_text"], height=200, disabled=True)


def page_drafts():
    hero("Draft review", "Nothing reaches a customer until a person approves it. Edit, approve or reject below.",
         "Human in the loop")
    status = st.segmented_control("Show", ["draft", "approved", "rejected"], default="draft")
    drafts, err = call("GET", "/drafts", params={"status": status or "", "limit": 30})
    if show_error(err):
        return
    if not drafts:
        st.info("No drafts here. Create one from the Tickets page.")
        return
    reviewer = st.text_input("Your name", placeholder="Required to approve or reject")
    for d in drafts:
        with st.expander(f"Draft #{d['draft_id']} · ticket {d['ticket_id']} · {d['status']}",
                         expanded=(d["status"] == "draft" and len(drafts) == 1)):
            if d.get("review_flags"):
                st.warning("Review flags: " + ", ".join(d["review_flags"]))
            text = st.text_area("Reply text", d.get("final_text") or d["draft_text"], height=220,
                                key=f"txt_{d['draft_id']}", disabled=d["status"] != "draft")
            if d["status"] == "draft":
                note = st.text_input("Reason (if rejecting)", key=f"note_{d['draft_id']}")
                a, b = st.columns(2)
                if a.button("✅ Approve", key=f"ok_{d['draft_id']}", type="primary", disabled=not reviewer):
                    _, e = call("POST", f"/drafts/{d['draft_id']}/approve",
                                json={"reviewer": reviewer, "final_text": text})
                    if not show_error(e):
                        st.success("Approved.")
                        st.rerun()
                if b.button("❌ Reject", key=f"no_{d['draft_id']}", disabled=not reviewer):
                    _, e = call("POST", f"/drafts/{d['draft_id']}/reject",
                                json={"reviewer": reviewer, "note": note})
                    if not show_error(e):
                        st.success("Rejected.")
                        st.rerun()
            else:
                st.caption(f"Reviewed by {d.get('reviewer') or '—'}")


def page_sop():
    hero("Procedures manual", "Search MediLogix's support SOP. Every answer shows the page it came from.", "SOP search")
    q = st.text_input("What do you need to know?", placeholder="refund window, cold chain excursion, controlled medicines")
    mode = st.segmented_control("Search mode", ["hybrid", "vector", "keyword"], default="hybrid")
    if not q:
        return
    res, err = call("GET", "/sop/search", params={"q": q, "k": 5, "mode": mode or "hybrid"}, timeout=60)
    if show_error(err):
        return
    results = res.get("results", res) if isinstance(res, dict) else res
    if not results:
        st.info("Nothing found.")
        return
    for r in results:
        if isinstance(r, dict):
            text = r.get("text") or r.get("content") or r.get("chunk") or ""
            page = r.get("page") or r.get("page_number")
            extra = {k: v for k, v in r.items() if k not in ("text", "content", "chunk", "page", "page_number")}
            title = f"SOP p. {page}" if page is not None else "Passage"
            st.markdown(f'<div class="card"><h4>📄 {title}</h4>{text}</div>', unsafe_allow_html=True)
            if extra:
                st.caption(" · ".join(f"{k}: {v}" for k, v in extra.items()))
        else:
            st.markdown(f'<div class="card">{r}</div>', unsafe_allow_html=True)


{
    "🏠 Overview": page_overview,
    "🤖 Ask the Assistant": page_assistant,
    "📦 Orders": page_orders,
    "🎫 Tickets": page_tickets,
    "✍️ Draft Review": page_drafts,
    "📖 Procedures (SOP)": page_sop,
}[page]()