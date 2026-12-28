"""
MediLogix support console: a Streamlit demo on top of the backend API.

    pip install streamlit
    uvicorn app.main:app            # terminal 1: the API
    streamlit run ui/app.py         # terminal 2: this app, opens in the browser

The UI only talks to the API over HTTP, never to the database. That's how it would work at a client:
the API enforces the rules (masked text, approvals), and any screen built on it gets them for free.
"""

import os

import httpx
import streamlit as st

API = os.getenv("MEDILOGIX_API", "http://127.0.0.1:8000")

st.set_page_config(page_title="MediLogix Support Console", page_icon="💊", layout="wide")

CATEGORIES = ["shipment_status", "delivery_delay", "refund", "damaged_goods", "wrong_item", "invoice", "complaint", "other"]
POLICY_QUERY = {
    "refund": "refund window and approval limits",
    "damaged_goods": "damaged goods reporting window and photos",
    "wrong_item": "wrong item delivered pickup and replacement",
    "delivery_delay": "when is an order delayed and how to handle a delay",
    "shipment_status": "order status codes and what to tell the customer",
    "invoice": "invoice corrections and GST credit note",
    "complaint": "complaint escalation matrix",
}
FLAG_TEXT = {
    "mentions_patient": "Mentions a patient: don't repeat names",
    "complaint_escalate": "Complaint: may need a team lead",
    "money_or_replacement_decision": "Refund or replacement: a human must decide",
    "no_order_linked": "No order linked to this ticket",
    "order_not_found": "Order not found in the system",
    "order_status_unknown": "Order status is unknown (code 7)",
    "draft_contained_contact_details": "The model wrote contact details (masked)",
    "draft_may_promise_something": "The draft may promise something: check wording",
}


# ---------------------------------------------------------------- API helpers

def api(method: str, path: str, **kwargs):
    """Call the backend. Shows a readable error instead of a stack trace."""
    try:
        r = httpx.request(method, f"{API}{path}", timeout=180, **kwargs)
    except httpx.ConnectError:
        st.error(f"Can't reach the API at {API}. Start it with: uvicorn app.main:app")
        st.stop()
    if r.status_code >= 400:
        detail = r.json().get("detail", r.text) if r.headers.get("content-type", "").startswith("application/json") else r.text
        st.error(f"{r.status_code}: {detail}")
        return None
    return r.json()


@st.cache_data(ttl=60)
def cached_get(path: str, params: tuple = ()):
    r = httpx.get(f"{API}{path}", params=dict(params), timeout=60)
    r.raise_for_status()
    return r.json()


def show_flags(flags):
    for f in flags:
        st.warning(FLAG_TEXT.get(f, f), icon="⚠️")


# ---------------------------------------------------------------- sidebar

st.sidebar.title("MediLogix")
st.sidebar.caption("Support console (demo)")
page = st.sidebar.radio("Go to", ["Ticket queue", "Review drafts", "Ask the assistant", "Policy search", "Dashboard"])
reviewer = st.sidebar.text_input("Your agent ID", value="A001", help="Recorded when you approve or reject a draft")
health = api("GET", "/health")
if health:
    st.sidebar.success(f"API connected · {health['orders_in_db']:,} orders")


# ---------------------------------------------------------------- ticket queue

def ticket_queue():
    st.header("Ticket queue")
    c1, c2, c3 = st.columns([2, 2, 1])
    category = c1.selectbox("Category", ["(all)"] + CATEGORIES, index=CATEGORIES.index("refund") + 1)
    status = c2.selectbox("Status", ["(all)", "open", "pending", "resolved", "closed"], index=1)
    limit = c3.number_input("Show", 5, 100, 20, step=5)
    params = {"limit": limit}
    if category != "(all)":
        params["category"] = category
    if status != "(all)":
        params["status"] = status
    data = api("GET", "/tickets", params=params)
    if not data or not data["items"]:
        st.info("No tickets match these filters.")
        return
    st.caption(f"{data['total']:,} tickets match. Showing the newest {len(data['items'])}.")
    st.dataframe(
        [{"Ticket": t["ticket_id"], "Created": t["created_at"][:16].replace("T", " "), "Category": t["category"],
          "Status": t["status"], "Subject": t["subject"]} for t in data["items"]],
        hide_index=True, width="stretch")

    ticket_id = st.selectbox("Open a ticket", [t["ticket_id"] for t in data["items"]])
    ticket_detail(ticket_id)


def ticket_detail(ticket_id: str):
    d = api("GET", f"/tickets/{ticket_id}")
    if not d:
        return
    t, order, customer = d["ticket"], d["order"], d["customer"]
    st.divider()
    left, right = st.columns([3, 2])

    with left:
        st.subheader(f"{t['ticket_id']} · {t['subject']}")
        st.caption(f"{t['category'].replace('_', ' ')} · {t['status']} · {t['channel']} · {t['created_at'][:16].replace('T', ' ')}")
        st.markdown(f"> {t['body']}")
        if t["mentions_patient"]:
            st.warning(FLAG_TEXT["mentions_patient"], icon="⚠️")

        st.markdown("#### Reply draft")
        key = f"draft_{ticket_id}"
        if st.button("✍️ Draft a reply", key=f"btn_{ticket_id}"):
            with st.spinner("The local model is writing a draft…"):
                st.session_state[key] = api("POST", f"/tickets/{ticket_id}/draft")
        draft = st.session_state.get(key)
        if draft:
            review_box(draft)

    with right:
        st.markdown("#### Order")
        if order:
            st.metric("Status", order["status"].title())
            st.write(f"**Order** {order['order_id']} · ₹{float(order['amount_inr']):,.0f} · {order['warehouse']}")
            st.write(f"Ordered {str(order['ordered_at'])[:10]}"
                     + (f" · dispatched {str(order['dispatched_at'])[:10]}" if order["dispatched_at"] else ""))
            if order["status"] == "unknown":
                st.warning(FLAG_TEXT["order_status_unknown"], icon="⚠️")
        else:
            st.info("No order linked to this ticket.")
        st.markdown("#### Customer")
        if customer:
            st.write(f"**{customer['name']}** ({customer['type']}, {customer['city']})")
        else:
            st.info("Customer not found.")
        query = POLICY_QUERY.get(t["category"])
        if query:
            st.markdown("#### Relevant policy")
            results = api("GET", "/sop/search", params={"q": query, "k": 2})
            for r in results or []:
                with st.expander(f"SOP p. {r['page']} · {r['section']}"):
                    st.write(r["text"])


def review_box(draft: dict):
    show_flags(draft["review_flags"])
    if draft["status"] != "draft":
        st.success(f"Already {draft['status']} by {draft.get('reviewer')}.")
        st.write(draft.get("final_text") or draft["draft_text"])
        return
    text = st.text_area("Edit before approving", draft["draft_text"], height=160, key=f"text_{draft['draft_id']}")
    c1, c2, c3 = st.columns([1, 1, 2])
    note = c3.text_input("Reason (if rejecting)", key=f"note_{draft['draft_id']}")
    if c1.button("✅ Approve", key=f"ok_{draft['draft_id']}", type="primary"):
        r = api("POST", f"/drafts/{draft['draft_id']}/approve", json={"reviewer": reviewer, "final_text": text})
        if r:
            st.success("Approved. In production this would now go to the customer; this demo sends nothing.")
    if c2.button("❌ Reject", key=f"no_{draft['draft_id']}"):
        r = api("POST", f"/drafts/{draft['draft_id']}/reject", json={"reviewer": reviewer, "note": note or None})
        if r:
            st.info("Rejected. The reason is saved for the next round of evals.")


# ---------------------------------------------------------------- review queue

def review_drafts():
    st.header("Drafts waiting for review")
    drafts = api("GET", "/drafts", params={"status": "draft", "limit": 50})
    if not drafts:
        st.info("No drafts waiting. Create one from the ticket queue.")
        return
    for d in drafts:
        with st.expander(f"Draft {d['draft_id']} · ticket {d['ticket_id']} · {len(d['review_flags'])} flags · {d['model']}"):
            review_box(d)


# ---------------------------------------------------------------- assistant

def assistant():
    st.header("Ask the assistant")
    st.caption("Answers come from the orders, tickets and procedures manual. Every tool call is shown.")
    st.session_state.setdefault("chat", [])
    examples = ["What is the status of order ML-100002?", "How many open refund tickets are there?",
                "How many days does a customer have to request a refund?", "Delete all cancelled orders."]
    cols = st.columns(len(examples))
    clicked = next((q for c, q in zip(cols, examples) if c.button(q, width="stretch")), None)

    for m in st.session_state.chat:
        with st.chat_message(m["role"]):
            st.write(m["content"])
            for s in m.get("steps", []):
                with st.expander(f"🔧 {s['tool']}"):
                    st.json(s["arguments"])
                    st.code(s["result_preview"], language="json")

    question = st.chat_input("Ask about an order, ticket or policy") or clicked
    if question:
        st.session_state.chat.append({"role": "user", "content": question})
        with st.spinner("Thinking… (a small local model can take a while)"):
            out = api("POST", "/agent/ask", json={"question": question})
        if out:
            st.session_state.chat.append({"role": "assistant", "content": out["answer"] or "(no answer)",
                                          "steps": out["steps"]})
        st.rerun()
    if st.session_state.chat and st.button("Clear conversation"):
        st.session_state.chat = []
        st.rerun()


# ---------------------------------------------------------------- policy search

def policy_search():
    st.header("Policy search")
    q = st.text_input("Search the procedures manual", "refund window")
    mode = st.radio("Search mode", ["hybrid", "vector", "keyword"], horizontal=True,
                    help="Try the same question in each mode and compare")
    if q:
        for r in api("GET", "/sop/search", params={"q": q, "k": 4, "mode": mode}) or []:
            with st.container(border=True):
                st.markdown(f"**SOP p. {r['page']}** · {r['section']} · score {r['score']}")
                st.write(r["text"])


# ---------------------------------------------------------------- dashboard

def dashboard():
    st.header("Support dashboard")
    times = cached_get("/stats/support-times")
    cols = st.columns(len(times) * 2)
    for i, row in enumerate(times):
        cols[2 * i].metric(f"Avg first response {row['year']}", f"{float(row['avg_first_response_hours']):.1f} h",
                           help=f"Median {row['median_first_response_hours']} h, {row['tickets']:,} tickets")
        cols[2 * i + 1].metric(f"Avg time to close {row['year']}", f"{float(row['avg_hours_to_close']):.1f} h")

    left, right = st.columns(2)
    with left:
        st.subheader("Orders by status")
        st.bar_chart({r["status"]: r["orders"] for r in cached_get("/stats/orders-by-status")}, horizontal=True)
    with right:
        st.subheader("Open tickets by category")
        counts = {c: cached_get("/tickets", (("category", c), ("status", "open"), ("limit", 1)))["total"]
                  for c in CATEGORIES}
        st.bar_chart(counts, horizontal=True)

    st.subheader("Data quality")
    dq = cached_get("/stats/data-quality")
    c1, c2, c3 = st.columns(3)
    c1.metric("Orders", f"{dq['total_orders']:,}")
    c2.metric("Orders with unknown customer", f"{dq['orders_with_unknown_customer']:,}")
    c3.metric("Orders with unexplained status", f"{dq['orders_with_unexplained_status']:,}")


{"Ticket queue": ticket_queue, "Review drafts": review_drafts, "Ask the assistant": assistant,
 "Policy search": policy_search, "Dashboard": dashboard}[page]()
