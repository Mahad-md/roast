import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import PromptTemplate

load_dotenv(Path(__file__).with_name(".env"))

MAX_WORD_LENGTH = 50

prompt_template = PromptTemplate.from_template(
    "You are a witty, funny roaster. Given the single word below, roast it"
    " sarcastically in Roman Urdu in 1 to 2 punchy lines.\n\nWord: {input_text}"
)


@st.cache_resource
def get_model(api_key: str):
    return init_chat_model(
        model="openai/gpt-oss-120b",
        model_provider="groq",
        temperature=1,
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



def generate_roast(input_text: str) -> str:
    word = (input_text or "").strip()
    if not word:
        st.error("Please enter a word first.")
        return ""
    if len(word.split()) > 1:
        st.error("Please enter only one word.")
        return ""
    if len(word) > MAX_WORD_LENGTH:
        st.error(f"Please keep the word under {MAX_WORD_LENGTH + 1} characters.")
        return ""

    api_key = get_api_key()
    if not api_key:
        st.error("GROQ_API_KEY is missing. Add it to Streamlit Secrets or your local .env file.")
        return ""

    try:
        response = get_model(api_key).invoke(prompt_template.format(input_text=word))
        return response.content
    except Exception as exc:
        print(f"Model request failed: {type(exc).__name__}: {exc}")
        st.error("Could not get a roast from Groq. Check the logs for details.")
        return ""


st.set_page_config(page_title="AI Word Roaster", page_icon="🔥")
st.title("AI Word Roaster (Roman Urdu)")

with st.form("roast_form"):
    word_input = st.text_input("Enter One Word", placeholder="e.g., flower")
    submitted = st.form_submit_button("Roast It")

if submitted:
    with st.spinner("Cooking up a roast..."):
        roast = generate_roast(word_input)
    if roast:
        st.text_area("Roman Urdu Roast", value=roast, height=120)
