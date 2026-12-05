import json
import os
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

# Force override=True so updated .env keys always load cleanly
load_dotenv(override=True)

st.set_page_config(page_title="ZimAI Pulse — Company AI Utilization & Next-Step Diagnostic", layout="wide")

api_key = os.getenv("CAIMEX_API_KEY", "").strip()
base_url = os.getenv("CAIMEX_BASE_URL", "https://api.caimex.ai/v1").strip()
model_name = os.getenv("CAIMEX_MODEL", "caimex/auto").strip()

if not api_key:
    st.error("Missing CAIMEX_API_KEY in your .env file.")
    st.stop()

client = OpenAI(api_key=api_key, base_url=base_url)

# Sample Zimbabwean companies for one-click live demo
SAMPLE_COMPANIES = {
    "Mbare Fresh & Agro Traders (SME Retail)": {
        "sector": "Retail & Agribusiness",
        "employees": 12,
        "description": (
            "We sell groceries, cooking oil, and farm inputs in Harare. Customers message us on WhatsApp "
            "and pay via EcoCash or USD cash. Right now, two clerks reply manually on WhatsApp and write "
            "daily sales in a hardcover book. One manager occasionally uses ChatGPT on their phone to write "
            "WhatsApp promo messages, but we have no automated stock tracking or customer bot."
        ),
        "scores": {"customer": 20, "finance": 10, "operations": 25, "data": 20, "governance": 10},
    },
    "Chitungwiza QuickCare Pharmacy (Growing SME)": {
        "sector": "Healthcare & Retail",
        "employees": 28,
        "description": (
            "We operate two pharmacy branches with a POS system exporting CSV sales daily. We use an "
            "automated WhatsApp auto-responder for branch hours and basic stock queries, and our admin "
            "uses AI weekly to summarize supplier invoices. However, we still order stock manually and "
            "don't predict seasonal medicine shortages or personalize patient refill reminders."
        ),
        "scores": {"customer": 55, "finance": 45, "operations": 50, "data": 65, "governance": 40},
    },
    "ZimSwift Microfinance & Logistics (Mid-Market)": {
        "sector": "Fintech & Logistics",
        "employees": 85,
        "description": (
            "We process mobile loan applications and parcel deliveries nationwide. We have an AI chatbot "
            "handling 60% of customer status inquiries in English and Shona, automated OCR for ID verification, "
            "and a basic credit-scoring model. Next, we want predictive default early-warning alerts and "
            "automated voice/WhatsApp collections."
        ),
        "scores": {"customer": 80, "finance": 75, "operations": 70, "data": 85, "governance": 75},
    },
}

WEIGHTS = {
    "customer": 0.25,
    "finance": 0.25,
    "operations": 0.20,
    "data": 0.20,
    "governance": 0.10,
}

def classify_stage(rate: float) -> tuple[str, str]:
    if rate <= 15:
        return "Stage 1: Manual / Pre-AI", "No active AI workflows detected; operations rely on manual effort."
    elif rate <= 35:
        return "Stage 2: Ad-Hoc Explorer", "Isolated, informal AI usage without system integration."
    elif rate <= 60:
        return "Stage 3: Operational Adopter", "Active AI use in select tasks, ready for workflow integration."
    elif rate <= 85:
        return "Stage 4: Integrated Scaler", "Strong multi-department AI adoption backed by structured data."
    return "Stage 5: AI-Native Leader", "High-velocity AI automation across customer, data, and financial ops."

def analyze_with_caimex(company_name: str, sector: str, employees: int, description: str) -> dict:
    system_prompt = (
        "You are an Enterprise & SME AI Adoption Auditor for Zimbabwe (aligned with Econet AI, Yamurai, "
        "EcoChat AI, CAIMEx, and EcoCash ecosystems). Analyze the company description and return ONLY valid JSON "
        "with exact keys:\n"
        "- is_utilizing_ai (boolean)\n"
        "- evidence_found (list of strings)\n"
        "- pillar_scores (object with integer 0-100 scores for: customer, finance, operations, data, governance)\n"
        "- bottleneck (string: biggest barrier holding their AI utilization rate back)\n"
        "- immediate_next_step (string: single highest-ROI next step they should take in the next 30 days)\n"
        "- econet_caimex_solution (string: specific way to build/deploy that next step using CAIMEx models, "
        "WhatsApp/USSD bots like Yamurai/EcoChat, or mobile-money analytics)\n"
        "- projected_rate_after_next_step (integer 0-100)"
    )
    user_prompt = (
        f"Company: {company_name}\nSector: {sector}\nEmployees: {employees}\n"
        f"Operational Profile:\n{description}"
    )
    resp = client.chat.completions.create(
        model=model_name,
        temperature=0.1,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    raw = resp.choices[0].message.content.strip()
    cleaned = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    return json.loads(cleaned)

st.title("ZimAI Pulse — Company AI Utilization & Next-Step Diagnostic")
st.caption("Powered by CAIMEx | Assesses AI usage, calculates utilization rate, and prescribes the next growth step")

# Initialize open session state fields so ANY company can be entered freely
if "company_name" not in st.session_state:
    st.session_state.company_name = ""
    st.session_state.sector = ""
    st.session_state.employees = 10
    st.session_state.description = ""

def load_sample(key: str):
    if key == "clear":
        st.session_state.company_name = ""
        st.session_state.sector = ""
        st.session_state.employees = 10
        st.session_state.description = ""
    else:
        s = SAMPLE_COMPANIES[key]
        st.session_state.company_name = key.split(" (")[0]
        st.session_state.sector = s["sector"]
        st.session_state.employees = s["employees"]
        st.session_state.description = s["description"]

st.write("**Type any company directly below, or quick-load a demo profile:**")
b1, b2, b3, b4 = st.columns(4)
b1.button("Clear / Blank Company", on_click=load_sample, args=("clear",), use_container_width=True)
b2.button("Demo: SME Retail", on_click=load_sample, args=("Mbare Fresh & Agro Traders (SME Retail)",), use_container_width=True)
b3.button("Demo: Growing Pharmacy", on_click=load_sample, args=("Chitungwiza QuickCare Pharmacy (Growing SME)",), use_container_width=True)
b4.button("Demo: Mid-Market Fintech", on_click=load_sample, args=("ZimSwift Microfinance & Logistics (Mid-Market)",), use_container_width=True)

col_in1, col_in2 = st.columns([2, 1])
with col_in1:
    company_name = st.text_input(
        "Company Name",
        key="company_name",
        placeholder="Type any company name (e.g., Nelah Tech Hub, CABS, Delta, local salon...)",
    )
    description = st.text_area(
        "How does the company currently handle customers, sales, records, and tools?",
        key="description",
        height=130,
        placeholder="Describe how the business handles customer inquiries, payments, inventory/records, and any AI or software tools currently used...",
    )
with col_in2:
    sector = st.text_input(
        "Sector",
        key="sector",
        placeholder="e.g., Retail, Banking, Logistics, Tech, Agriculture",
    )
    employees = st.number_input("Team Size", min_value=1, max_value=50000, key="employees")

if st.button("Run AI Utilization & Next-Step Audit", type="primary"):
    if not company_name.strip() or not description.strip():
        st.warning("Enter a Company Name and describe its current operations first.")
        st.stop()

    with st.spinner("Auditing company AI utilization on CAIMEx..."):
        try:
            result = analyze_with_caimex(company_name, sector, employees, description)
            p = result.get("pillar_scores", {"customer": 0, "finance": 0, "operations": 0, "data": 0, "governance": 0})
            utilization_rate = round(
                p.get("customer", 0) * WEIGHTS["customer"]
                + p.get("finance", 0) * WEIGHTS["finance"]
                + p.get("operations", 0) * WEIGHTS["operations"]
                + p.get("data", 0) * WEIGHTS["data"]
                + p.get("governance", 0) * WEIGHTS["governance"],
                1,
            )
            stage_title, stage_desc = classify_stage(utilization_rate)
            is_using = result.get("is_utilizing_ai", utilization_rate > 15)

            st.divider()
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Utilizing AI?", "YES" if is_using else "NO (Pre-AI)")
            m2.metric("AI Utilization Rate", f"{utilization_rate}%")
            m3.metric("Maturity Stage", stage_title.split(":")[0])
            m4.metric("Target Rate (After Next Step)", f"{result.get('projected_rate_after_next_step', min(100, int(utilization_rate + 20)))}%")

            st.info(f"**{stage_title}** — {stage_desc}")

            c_left, c_right = st.columns(2)
            with c_left:
                st.subheader("Utilization Breakdown by Function")
                chart_df = pd.DataFrame({
                    "Function": ["Customer Engagement", "Sales & Finance", "Internal Operations", "Data Readiness", "Governance & Adoption"],
                    "Utilization (%)": [p.get("customer", 0), p.get("finance", 0), p.get("operations", 0), p.get("data", 0), p.get("governance", 0)],
                }).set_index("Function")
                st.bar_chart(chart_df)

                st.subheader("Detected AI Signals & Evidence")
                for item in result.get("evidence_found", []):
                    st.write(f"- {item}")

            with c_right:
                st.subheader("Primary Bottleneck")
                st.warning(result.get("bottleneck", "Unstructured manual workflows."))

                st.subheader("Recommended Immediate Next Step (30-Day Action)")
                st.success(result.get("immediate_next_step", ""))

                st.subheader("How to Execute via Econet AI & CAIMEx")
                st.write(result.get("econet_caimex_solution", ""))

        except Exception as e:
            st.error(f"Audit error: {e}")