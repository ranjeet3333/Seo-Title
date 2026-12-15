import io
import json
import re
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests
import streamlit as st
from openai import OpenAI

DEFAULT_MODEL_ID = "nvidia/nemotron-3.5-super-vl-120b-a12b"
DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"

st.set_page_config(page_title="Advanced SEO Content Funnel", layout="wide")
st.title("Advanced One-Click SEO Automation Funnel")

# Session state initialize karein
for key, default in [
    ("fetched_models", []),
    ("result_df", None),
    ("last_title_col", None),
]:
    if key not in st.session_state:
        st.session_state[key] = default


def normalize_input_title(text: str) -> str:
    """Slug/hyphen wale titles ko readable sentence banata hai."""
    text = str(text or "")
    text = re.sub(r"[-_/|+]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_output_title(text: str) -> str:
    """Special characters hatata hai par words ko chipakne nahi deta."""
    text = normalize_input_title(text)
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def fetch_models_from_api(base_url: str, api_key: str) -> tuple[list[str], str]:
    try:
        client = OpenAI(base_url=base_url.strip(), api_key=api_key.strip())
        models = client.models.list()
        ids = sorted([m.id for m in models.data if getattr(m, "id", None)])
        return ids, ""
    except Exception as e:
        return [], str(e)


@st.cache_data(ttl=1800)
def fetch_multi_country_trends(countries_csv: str, max_per_country: int = 15) -> tuple[list[str], dict]:
    codes = [c.strip().upper() for c in countries_csv.split(",") if c.strip()]
    all_trends = []
    by_country = {}
    for code in codes:
        url = f"https://trends.google.com/trending/rss?geo={code}"
        try:
            resp = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
            resp.raise_for_status()
            root = ET.fromstring(resp.content)
            items = [
                item.find("title").text.strip()
                for item in root.findall(".//item")[:max_per_country]
                if item.find("title") is not None and item.find("title").text
            ]
            by_country[code] = items
            for t in items:
                if t not in all_trends:
                    all_trends.append(t)
        except Exception:
            by_country[code] = []
    return all_trends, by_country


def fetch_autocomplete(query: str, country_code: str = "US") -> list[str]:
    clean_q = " ".join(clean_output_title(query).split()[:5])
    if not clean_q:
        return []
    try:
        resp = requests.get(
            "https://suggestqueries.google.com/complete/search",
            params={"client": "firefox", "hl": "en", "gl": country_code.lower(), "q": clean_q},
            timeout=5,
        )
        data = resp.json()
        return data[1][:6] if isinstance(data, list) and len(data) > 1 else []
    except Exception:
        return []


def extract_json_object(raw_text: str) -> dict:
    # Nemotron/reasoning models ke <think>...</think> blocks hataiye
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    try:
        return json.loads(cleaned)
    except Exception:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise ValueError(f"Valid JSON nahi mila. Model reply: {cleaned[:200]}")


def process_single_row(
    idx: int,
    raw_title: str,
    base_url: str,
    api_key: str,
    model_id: str,
    trends: list[str],
    custom_keywords: str,
    n_cat: int,
    n_tags: int,
    max_title_len: int,
    custom_instruction: str,
    use_autocomplete: bool,
    primary_country: str,
    temperature: float,
    max_tokens: int,
    delay: float,
) -> tuple[int, dict]:
    readable_title = normalize_input_title(raw_title)
    if not readable_title:
        return idx, {
            "Rewritten_Title": "",
            "Description": "",
            "Categories": "",
            "Tags": "",
            "Slug": "",
            "Status": "Skipped (Empty)",
        }

    ac_terms = fetch_autocomplete(readable_title, primary_country) if use_autocomplete else []
    trend_hint = ", ".join(trends[:12]) if trends else "None"
    ac_hint = ", ".join(ac_terms) if ac_terms else "None"
    extra_kw = custom_keywords.strip() if custom_keywords.strip() else "None"

    prompt = f"""You are an SEO metadata generator for an English video catalog.
Original Title: "{readable_title}"
Regional Trends (use only if naturally relevant): {trend_hint}
Search Suggestions: {ac_hint}
Extra Focus Keywords: {extra_kw}
Extra Rules: {custom_instruction}

Return ONLY a valid raw JSON object (no markdown, no explanation) with these exact keys:
- "rewritten_title": Clean, catchy English SEO title under {max_title_len} characters, NO special characters or punctuation, words separated by single spaces.
- "description": Engaging 2 to 3 sentence SEO meta description in natural English.
- "categories": Comma-separated string of at least {n_cat} relevant categories.
- "tags": Comma-separated string of at least {n_tags} high-intent English search tags (no hashtags).
"""

    client = OpenAI(base_url=base_url.strip(), api_key=api_key.strip())
    last_error = ""

    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=model_id.strip(),
                messages=[
                    {
                        "role": "system",
                        "content": "You output only compact, strictly valid JSON with no preamble or markdown fences.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            msg = response.choices[0].message
            content = (msg.content or "").strip()
            if not content:
                reasoning = getattr(msg, "reasoning_content", "") or ""
                content = reasoning.strip()

            data = extract_json_object(content)

            rewritten = clean_output_title(data.get("rewritten_title", readable_title))
            slug = re.sub(r"\s+", "-", rewritten.lower()).strip("-")

            if delay > 0:
                time.sleep(delay)

            return idx, {
                "Rewritten_Title": rewritten,
                "Description": str(data.get("description", "")).strip(),
                "Categories": str(data.get("categories", "")).strip(),
                "Tags": str(data.get("tags", "")).strip(),
                "Slug": slug,
                "Status": "Success",
            }
        except Exception as e:
            last_error = str(e)
            if "404" in last_error or "401" in last_error:
                break
            time.sleep(1.5 * (attempt + 1))

    fallback_title = clean_output_title(readable_title)
    return idx, {
        "Rewritten_Title": fallback_title,
        "Description": f"ERROR: {last_error[:250]}",
        "Categories": "",
        "Tags": "",
        "Slug": re.sub(r"\s+", "-", fallback_title.lower()).strip("-"),
        "Status": "Failed",
    }


# ==================== SIDEBAR ====================
with st.sidebar:
    st.header("1. API & Model Setup")
    base_url = st.text_input(
        "API Base URL",
        value=DEFAULT_BASE_URL,
        help="NVIDIA NIM default hai. Zaroorat ho to koi bhi OpenAI-compatible URL daal sakte hain.",
    )
    default_key = st.secrets.get("NVIDIA_API_KEY", "") if hasattr(st, "secrets") else ""
    api_key = st.text_input("NVIDIA API Key", value=default_key, type="password")

    if st.button("Fetch Available Models (Optional)", use_container_width=True):
        if not api_key:
            st.error("Pehle API Key daalein.")
        else:
            with st.spinner("Live models fetch ho rahe hain..."):
                models, err = fetch_models_from_api(base_url, api_key)
                if err:
                    st.error(f"Models fetch fail: {err}")
                else:
                    st.session_state["fetched_models"] = models
                    st.success(f"{len(models)} live models mile!")

    selected_model = DEFAULT_MODEL_ID
    if st.session_state["fetched_models"]:
        filter_kw = st.text_input("Model filter karein", value="nemotron")
        filtered = [
            m for m in st.session_state["fetched_models"]
            if filter_kw.lower() in m.lower()
        ] or st.session_state["fetched_models"]
        default_idx = filtered.index(DEFAULT_MODEL_ID) if DEFAULT_MODEL_ID in filtered else 0
        selected_model = st.selectbox("Fetched Model chunein", filtered, index=default_idx)

    active_model_id = st.text_input(
        "Active Model ID",
        value=selected_model,
    ).strip()

    if st.button("Test API Connection (1 Test Call)", use_container_width=True):
        if not api_key or not active_model_id:
            st.error("API Key aur Model ID dono zaroori hain.")
        else:
            with st.spinner(f"Testing {active_model_id}..."):
                _, test_res = process_single_row(
                    idx=0,
                    raw_title="Top-10-Action-Movie-Highlights-In-HD",
                    base_url=base_url,
                    api_key=api_key,
                    model_id=active_model_id,
                    trends=[],
                    custom_keywords="",
                    n_cat=3,
                    n_tags=5,
                    max_title_len=65,
                    custom_instruction="Keep it crisp and SEO friendly.",
                    use_autocomplete=False,
                    primary_country="US",
                    temperature=0.4,
                    max_tokens=2048,
                    delay=0.0,
                )
                if test_res["Status"] == "Success":
                    st.success("API Connected! Sample Title: " + test_res["Rewritten_Title"])
                else:
                    st.error(test_res["Description"])

    st.divider()
    st.header("2. Manual Trends & Keywords")
    manual_countries = st.text_input(
        "Target Country Code(s) manually enter karein",
        value="US, GB, CA, AU",
        help="Koi bhi 2-letter ISO code daalein (jaise US, IN, GB, CA, AU, DE). Multiple ke liye comma lagayein.",
    )
    custom_keywords = st.text_input(
        "Custom Extra Keywords (Optional)",
        placeholder="e.g. full hd, latest, trending, viral",
    )
    use_autocomplete = st.checkbox("Google Search Autocomplete use karein", value=False)

    st.divider()
    st.header("3. Output & Speed Settings")
    max_title_len = st.slider("Max Rewritten Title Length", 40, 110, 70)
    num_categories = st.number_input("Min Categories", min_value=1, max_value=15, value=5)
    num_tags = st.number_input("Min Tags", min_value=5, max_value=40, value=20)
    temperature = st.slider("Creativity (Temperature)", 0.1, 1.0, 0.5, 0.1)
    max_tokens = st.slider("Max Output Tokens", 512, 4096, 2048, 256, help="Thinking models ke liye 2048 safe rehta hai.")
    max_workers = st.slider("Parallel Speed (Workers)", 1, 5, 2, help="Rate limit aaye to 1 par rakhein.")
    batch_delay = st.slider("Delay per row (seconds)", 0.0, 2.0, 0.2, 0.1)

    custom_instruction = st.text_area(
        "Custom Prompt Rules",
        value="Target Tier-1 English search intent (US, UK, CA, AU). Keep titles natural, clickable, and strictly without punctuation or special symbols.",
        height=90,
    )

# ==================== TRENDS BAR ====================
trends_list, trends_map = fetch_multi_country_trends(manual_countries)
primary_country = manual_countries.split(",")[0].strip().upper() or "US"
if trends_list:
    with st.expander(f"Live Trends Loaded ({len(trends_list)} keywords from {manual_countries.upper()})", expanded=False):
        for c_code, c_items in trends_map.items():
            st.markdown(f"**{c_code}:** " + (", ".join(c_items[:12]) if c_items else "No trends fetched"))
else:
    st.info(f"'{manual_countries}' ke liye RSS trends nahi mile (valid 2-letter code jaise US, IN, GB try karein). Processing bina trends ke bhi chal jayegi.")

# ==================== MAIN TABS ====================
tab_bulk, tab_single = st.tabs(["Bulk Excel / CSV Funnel", "Single Title Quick Tool"])

with tab_single:
    single_input = st.text_input("Koi ek title paste karein (hyphens ho to bhi chalega)")
    if st.button("Generate SEO Metadata", key="single_btn"):
        if not api_key or not active_model_id:
            st.error("Sidebar me API Key aur Model ID set karein.")
        elif not single_input.strip():
            st.warning("Title enter karein.")
        else:
            with st.spinner("Generating..."):
                _, out = process_single_row(
                    0, single_input, base_url, api_key, active_model_id,
                    trends_list, custom_keywords, int(num_categories), int(num_tags),
                    int(max_title_len), custom_instruction, use_autocomplete,
                    primary_country, float(temperature), int(max_tokens), 0.0
                )
                if out["Status"] == "Success":
                    st.success("Done!")
                    st.text_input("Rewritten Title", value=out["Rewritten_Title"])
                    st.text_area("SEO Description", value=out["Description"], height=90)
                    st.text_input("Categories", value=out["Categories"])
                    st.text_area("Tags", value=out["Tags"], height=90)
                    st.text_input("URL Slug", value=out["Slug"])
                else:
                    st.error(out["Description"])

with tab_bulk:
    uploaded_file = st.file_uploader("Excel (.xlsx) ya CSV file upload karein", type=["xlsx", "csv"])

    if uploaded_file:
        # dtype=str se raw URLs (%20 etc.) bilkul safe rehte hain
        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file, dtype=str).fillna("")
        else:
            df = pd.read_excel(uploaded_file, dtype=str).fillna("")

        st.write(f"Total rows loaded: **{len(df)}** | Columns: `{', '.join(df.columns)}`")
        st.dataframe(df.head(5), use_container_width=True)

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            title_col = st.selectbox("Title wala column chunein", df.columns.tolist())
        with col2:
            start_row = st.number_input("Start Row (0 se)", min_value=0, max_value=max(0, len(df) - 1), value=0)
        with col3:
            end_row = st.number_input("End Row", min_value=1, max_value=len(df), value=min(50, len(df)))
        with col4:
            remove_dupes = st.checkbox("Duplicate titles skip karein", value=True)

        if st.button("Start Bulk Processing", type="primary"):
            if not api_key or not active_model_id:
                st.error("Sidebar me API Key aur Model ID check karein.")
                st.stop()

            work_df = df.iloc[int(start_row):int(end_row)].copy().reset_index(drop=True)
            if remove_dupes:
                before = len(work_df)
                work_df = work_df.drop_duplicates(subset=[title_col]).reset_index(drop=True)
                if len(work_df) < before:
                    st.info(f"{before - len(work_df)} duplicate titles hata diye gaye.")

            st.session_state["last_title_col"] = title_col
            progress = st.progress(0)
            status_box = st.empty()
            results_map = {}

            total = len(work_df)
            done = 0

            with ThreadPoolExecutor(max_workers=int(max_workers)) as executor:
                futures = {
                    executor.submit(
                        process_single_row,
                        i,
                        str(work_df.at[i, title_col]),
                        base_url,
                        api_key,
                        active_model_id,
                        trends_list,
                        custom_keywords,
                        int(num_categories),
                        int(num_tags),
                        int(max_title_len),
                        custom_instruction,
                        use_autocomplete,
                        primary_country,
                        float(temperature),
                        int(max_tokens),
                        float(batch_delay),
                    ): i
                    for i in range(total)
                }

                for future in as_completed(futures):
                    idx, res = future.result()
                    results_map[idx] = res
                    done += 1
                    progress.progress(done / total)
                    status_box.text(f"Processed {done}/{total} | Last Status: {res['Status']}")

            res_df = pd.DataFrame([results_map[i] for i in range(total)])
            final_df = pd.concat([work_df, res_df], axis=1)
            st.session_state["result_df"] = final_df

    # Results, Retry Failed, aur Download Section
    if st.session_state["result_df"] is not None:
        final_df = st.session_state["result_df"]
        retry_col = st.session_state.get("last_title_col") or final_df.columns[0]
        success_count = int((final_df["Status"] == "Success").sum())
        fail_count = int((final_df["Status"] == "Failed").sum())

        m1, m2, m3 = st.columns(3)
        m1.metric("Total Rows", len(final_df))
        m2.metric("Success", success_count)
        m3.metric("Failed", fail_count)

        if fail_count > 0 and st.button("Retry Failed Rows Only"):
            failed_indices = final_df.index[final_df["Status"] == "Failed"].tolist()
            retry_progress = st.progress(0)
            for count, idx in enumerate(failed_indices, start=1):
                _, res = process_single_row(
                    idx,
                    str(final_df.at[idx, retry_col]),
                    base_url,
                    api_key,
                    active_model_id,
                    trends_list,
                    custom_keywords,
                    int(num_categories),
                    int(num_tags),
                    int(max_title_len),
                    custom_instruction,
                    use_autocomplete,
                    primary_country,
                    float(temperature),
                    int(max_tokens),
                    float(batch_delay),
                )
                for col_name, val in res.items():
                    final_df.at[idx, col_name] = val
                retry_progress.progress(count / len(failed_indices))
            st.session_state["result_df"] = final_df
            st.rerun()

        st.dataframe(final_df, use_container_width=True)

        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            final_df.to_excel(writer, index=False, sheet_name="Processed_SEO")
            if trends_list:
                pd.DataFrame({"Live_Trends": trends_list}).to_excel(
                    writer, index=False, sheet_name="Trends_Used"
                )

        st.download_button(
            label="Download Ready Excel (.xlsx)",
            data=buffer.getvalue(),
            file_name="seo_funnel_output.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary",
        )
