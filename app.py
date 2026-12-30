import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import PromptTemplate

load_dotenv(Path(__file__).with_name(".env"))

MAX_INPUT_LENGTH = 200

prompt_template = PromptTemplate.from_template(
    "You are a top-tier Pakistani stand-up comedian on a live stage with a"
    " sold-out crowd that paid good money to laugh until their stomachs hurt."
    " Someone from the audience just yelled out the topic below. Destroy it"
    " with a killer, mic-drop roast in pure, natural Roman Urdu.\n\n"
    "How to nail the comedy:\n"
    "- Hit a nerve with brutal, relatable Pakistani truths (desi parents,"
    " rishta aunties, pocket money, toxic office culture, Karachi/Lahore"
    " chaos, fake confidence).\n"
    "- Build a sharp setup, escalate with absurd exaggeration, and land a"
    " sudden, unexpected punchline that gets a standing ovation.\n"
    "- Sound like a real live performer talking to the crowd—ZERO robotic"
    " translations, ZERO dictionary jokes, ZERO politeness, and NO safe"
    " clichés.\n"
    "- Keep it to 2 to 4 punchy, breathless lines max.\n\n"
    "Examples of the energy and timing you MUST match:\n"
    "Topic: Alarm\n"
    "Roast: Subah 7 baje ka alarm duniya ka sab se bara jhoot hai. Ye tujhe"
    " uthane nahi aata, ye sirf is liye bajta hai taake tu sleep mode pe daal"
    " ke apni zindagi ke agle 10 minute kharab hone ka countdown shuru kare.\n\n"
    "Topic: Monday morning\n"
    "Roast: Monday morning wo rishtedaar hai jo bina bataye ghar aa jata hai"
    " aur aate hi poochta hai 'aur beta, zindagi mein kuch kar rahe ho?'—bhai"
    " neend poori nahi hui aur tu future ka hisaab maang raha hai.\n\n"
    "Now kill the crowd with this one:\n"
    "Topic: {input_text}\n"
    "Roast:"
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
    text = (input_text or "").strip()
    if not text:
        st.error("Please enter a word or phrase first.")
        return ""
    if len(text) > MAX_INPUT_LENGTH:
        st.error(f"Please keep your input under {MAX_INPUT_LENGTH + 1} characters.")
        return ""

    api_key = get_api_key()
    if not api_key:
        st.error("GROQ_API_KEY is missing. Add it to Streamlit Secrets or your local .env file.")
        return ""

    try:
        response = get_model(api_key).invoke(prompt_template.format(input_text=text))
        return response.content
    except Exception as exc:
        print(f"Model request failed: {type(exc).__name__}: {exc}")
        st.error("Could not get a roast from Groq. Check the logs for details.")
        return ""


st.set_page_config(page_title="AI Roaster", page_icon="🔥")
st.title("AI Roaster (Roman Urdu)")

with st.form("roast_form"):
    word_input = st.text_input(
        "Enter a word or phrase",
        placeholder="e.g., flower, Monday morning, late night chai",
    )
    submitted = st.form_submit_button("Roast It")

if submitted:
    with st.spinner("Cooking up a roast..."):
        roast = generate_roast(word_input)
    if roast:
        st.text_area("Roman Urdu Roast", value=roast, height=120)
