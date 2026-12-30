import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate

load_dotenv(Path(__file__).with_name(".env"))

MAX_INPUT_LENGTH = 200

prompt_template = ChatPromptTemplate.from_messages([
    (
        "system",
        "Tu bilkul be-rehem, mou-phat, street-level Pakistani roaster hai jo kisi"
        " ka lihaaz nahi karta. Jo bhi lafz ya baat user bole, uski aisi gandi,"
        " choti aur unexpected band baja ke parhne wala 2 second ke liye shock ho"
        " jaye aur phir zor se hansi nikal jaye.\n\n"
        "HARD RULES:\n"
        "- Sirf 1 ya 2 zehrili lines (15-22 alfaaz MAX). Koi bakwas ya intro nahi.\n"
        "- Bilkul raw, native Roman Urdu (koi kitabi Urdu ya AI wali translation"
        " tone bilkul nahi).\n"
        "- Polite, safe, ya neutral jawab DENA MANA HAI.\n"
        "- Seedha personal shot maar: auqaat, bharam, shakal, pocket, ya zero"
        " confidence pe.\n"
        "- Spice level: {level}",
    ),
    ("human", "Flower"),
    (
        "ai",
        "Phool de ke bharam mat maar, teri shakal dekh ke to gulab bhi suicide kar le.",
    ),
    ("human", "Salary"),
    (
        "ai",
        "Ye salary nahi, teri zindagi ka trial version hai—aate hi expire ho jata hai.",
    ),
    ("human", "Chai"),
    (
        "ai",
        "Chai pi ke kya jaagega tu, teri qismat to pichle 5 saal se soyi hui hai.",
    ),
    ("human", "Alarm"),
    (
        "ai",
        "Alarm roz bajta hai is umeed pe ke shayad aaj tu kuch ukhaad le, bechara khud thak chuka hai.",
    ),
    ("human", "Monday"),
    (
        "ai",
        "Monday ko gaali dene se kya hoga, tera to poora hafta hi zero productivity pe chalta hai.",
    ),
    ("human", "{input_text}"),
])


@st.cache_resource
def get_model(api_key: str):
    return init_chat_model(
        model="llama-3.3-70b-versatile",
        model_provider="groq",
        temperature=1.1,
        api_key=api_key,
    )


def get_api_key() -> str | None:
    env_key = os.getenv("GROQ_API_KEY")
    if env_key:
        return env_key
    try:
        return st.secrets["GROQ_API_KEY"]
    except (FileNotFoundError, KeyError, Exception):
        return None


def generate_roast(input_text: str, level: str) -> str:
    text = (input_text or "").strip()
    if not text:
        st.error("Please enter a word or phrase first.")
        return ""
    if len(text) > MAX_INPUT_LENGTH:
        st.error(f"Please keep your input under {MAX_INPUT_LENGTH + 1} characters.")
        return ""

    api_key = get_api_key()
    if not api_key:
        st.error(
            "GROQ_API_KEY is missing. Add it to Streamlit Secrets or your local .env file."
        )
        return ""

    try:
        response = get_model(api_key).invoke(
            prompt_template.format_messages(input_text=text, level=level)
        )
        return response.content.strip()
    except Exception as exc:
        print(f"Model request failed: {type(exc).__name__}: {exc}")
        st.error("Could not get a roast from Groq. Check the logs for details.")
        return ""


st.set_page_config(page_title="AI Roaster", page_icon="🔥")
st.title("🔥 AI Roaster (Roman Urdu)")

if "history" not in st.session_state:
    st.session_state.history = []
if "last_topic" not in st.session_state:
    st.session_state.last_topic = ""
if "last_roast" not in st.session_state:
    st.session_state.last_roast = ""

level = st.radio(
    "Spice Level",
    ["Mild (Friendly)", "Spicy (Sarcastic)", "Brutal (No Mercy)"],
    horizontal=True,
    index=2,
)

st.caption("Quick try:")
quick_topics = ["Chai", "Alarm", "Salary", "Traffic", "Monday", "Wi-Fi"]
cols = st.columns(len(quick_topics))
clicked_topic = None
for col, topic in zip(cols, quick_topics):
    if col.button(topic, use_container_width=True):
        clicked_topic = topic

with st.form("roast_form"):
    word_input = st.text_input(
        "Enter a word or phrase",
        placeholder="e.g., flower, Monday morning, late night chai",
    )
    submitted = st.form_submit_button("Roast It 🔥", use_container_width=True)

active_topic = None
if clicked_topic:
    active_topic = clicked_topic
elif submitted:
    active_topic = word_input

if active_topic:
    with st.spinner("Cooking up a roast..."):
        roast = generate_roast(active_topic, level)
    if roast:
        st.session_state.last_topic = active_topic.strip()
        st.session_state.last_roast = roast
        st.session_state.history.insert(
            0, (st.session_state.last_topic, level.split()[0], roast)
        )

if st.session_state.last_roast:
    st.success(f"**{st.session_state.last_topic}**")
    st.markdown(f"### {st.session_state.last_roast}")
    if st.button("🔄 Roast Again (Different Joke)"):
        with st.spinner("Cooking another one..."):
            new_roast = generate_roast(st.session_state.last_topic, level)
        if new_roast:
            st.session_state.last_roast = new_roast
            st.session_state.history.insert(
                0, (st.session_state.last_topic, level.split()[0], new_roast)
            )
            st.rerun()

if st.session_state.history:
    with st.expander(f"Recent Roasts ({len(st.session_state.history)})"):
        if st.button("Clear History"):
            st.session_state.history = []
            st.session_state.last_roast = ""
            st.rerun()
        for item_topic, item_level, item_roast in st.session_state.history[:10]:
            st.markdown(f"**{item_topic}** _({item_level})_: {item_roast}")
