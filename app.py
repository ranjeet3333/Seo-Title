import io
import json
import re
import time
import xml.etree.ElementTree as ET
import pandas as pd
import requests
import streamlit as st
from openai import OpenAI

st.set_page_config(page_title="SEO Content Funnel", layout="wide")
st.title("One-Click SEO Automation Funnel")

# Sidebar Configuration
with st.sidebar:
    st.header("API & Funnel Settings")
    default_key = st.secrets.get("NVIDIA_API_KEY", "") if hasattr(st, "secrets") else ""
    api_key = st.text_input("NVIDIA API Key", value=default_key, type="password")
    model_id = st.text_input(
        "NVIDIA Model ID (dashboard se verify karein)",
        value="nvidia/nemotron-3.5-super"
    )
    geo = st.selectbox("Target Country (Trends)", ["US", "GB", "CA", "AU", "IN"], index=0)
    batch_delay = st.slider("Delay per row (seconds - rate limit ke liye)", 0.2, 3.0, 0.5)
    num_categories = st.number_input("Min Categories", min_value=1, max_value=10, value=5)
    num_tags = st.number_input("Min Tags", min_value=5, max_value=30, value=20)


@st.cache_data(ttl=3600)
def fetch_google_trends(country_code: str) -> list[str]:
    url = f"https://trends.google.com/trending/rss?geo={country_code}"
    try:
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
        return [item.find("title").text for item in root.findall(".//item")[:20] if item.find("title") is not None]
    except Exception:
        return []


def clean_title(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9\s]", "", str(text)).strip()


def process_single_title(client: OpenAI, model: str, raw_title: str, trends: list[str], n_cat: int, n_tags: int) -> dict:
    trend_hint = ", ".join(trends[:10]) if trends else "general high-search English terms"
    prompt = f"""
You are an SEO specialist targeting Tier-1 English audiences (US, UK, CA, AU).
Original Title: "{raw_title}"
Current Regional Trends (use only if naturally relevant): {trend_hint}

Return ONLY valid JSON with these exact keys:
- "rewritten_title": Catchy SEO title in English, NO special characters or punctuation, max 70 chars.
- "description": Engaging 2-3 sentence SEO meta description.
- "categories": Comma-separated string of at least {n_cat} relevant categories.
- "tags": Comma-separated string of at least {n_tags} high-intent search tags.
"""
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.5,
                max_tokens=512,
            )
            content = response.choices[0].message.content.strip()
            match = re.search(r"\{.*\}", content, re.DOTALL)
            data = json.loads(match.group(0) if match else content)
            return {
                "Rewritten_Title": clean_title(data.get("rewritten_title", raw_title)),
                "Description": str(data.get("description", "")).strip(),
                "Categories": str(data.get("categories", "")).strip(),
                "Tags": str(data.get("tags", "")).strip(),
            }
        except Exception as e:
            if attempt == 2:
                return {
                    "Rewritten_Title": clean_title(raw_title),
                    "Description": f"ERROR: {e}",
                    "Categories": "",
                    "Tags": "",
                }
            time.sleep(2 * (attempt + 1))


# Main Area
trends_list = fetch_google_trends(geo)
if trends_list:
    st.caption(f"Live Trends ({geo}): " + " | ".join(trends_list[:8]))

uploaded_file = st.file_uploader("Excel (.xlsx) ya CSV file upload karein", type=["xlsx", "csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file) if uploaded_file.name.endswith(".csv") else pd.read_excel(uploaded_file)
    st.write(f"Total rows loaded: **{len(df)}**")
    st.dataframe(df.head(5), use_container_width=True)

    title_col = st.selectbox("Title wala column chunein", df.columns.tolist())
    max_rows = st.number_input("Kitni rows process karni hain? (0 = sabhi)", min_value=0, max_value=len(df), value=min(50, len(df)))

    if st.button("Start Processing", type="primary"):
        if not api_key:
            st.error("Pehle sidebar ya Secrets me NVIDIA API Key daalein.")
            st.stop()

        client = OpenAI(base_url="https://integrate.api.nvidia.com/v1", api_key=api_key)
        work_df = df.copy() if max_rows == 0 else df.head(int(max_rows)).copy()

        results = []
        progress = st.progress(0)
        status = st.empty()

        for idx, row in enumerate(work_df.itertuples(), start=1):
            raw_title = str(getattr(row, title_col, ""))
            status.text(f"Processing row {idx}/{len(work_df)}: {raw_title[:60]}...")
            res = process_single_title(client, model_id, raw_title, trends_list, num_categories, num_tags)
            results.append(res)
            progress.progress(idx / len(work_df))
            time.sleep(batch_delay)

        res_df = pd.DataFrame(results)
        final_df = pd.concat([work_df.reset_index(drop=True), res_df], axis=1)

        st.success("Processing complete!")
        st.dataframe(final_df.head(10), use_container_width=True)

        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            final_df.to_excel(writer, index=False, sheet_name="Processed_SEO")

        st.download_button(
            label="Download Ready Excel (.xlsx)",
            data=buffer.getvalue(),
            file_name="seo_funnel_output.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
