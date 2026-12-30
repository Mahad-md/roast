import json
import os
import random
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate

from quick_roasts import QUICK_ROASTS

load_dotenv(Path(__file__).with_name(".env"))

MAX_INPUT_LENGTH = 200

# The model works out the joke in English first, then says it in Roman Urdu:
# asking for Roman Urdu directly gave broken grammar and jokes with no point.
SYSTEM_PROMPT = """\
You are the funniest person in a Pakistani friends' WhatsApp group. The user sends a topic; roast the user about it.

A good roast picks one specific, true, everyday habit around the topic and flips it in the last few words. It makes sense on first read and stops on the funny part.

Write simple, grammatically complete Roman Urdu the way people in Karachi and Lahore type it: tu/tera, full verbs ("karta hai", not "karta"), everyday words, and English words only where Pakistanis normally use them. Two short sentences at most, about 20 words. Build it from short plain clauses like the examples do.

Spice level: {level}. Mild is friendly teasing about a harmless habit. Spicy catches the user in a lie or excuse. Brutal goes for the user's ego: looks, love life, career or laziness. Never use gaali, religion, caste, death or disability.

Reply with a JSON object: "ideas" is a list of three different short joke ideas in English (habit, then twist), "best" is the funniest and clearest idea, and "roast" is that idea written in natural Roman Urdu, as a native speaker would say it rather than a word-for-word translation. The examples (topic | idea | roast) show the standard; write a new joke rather than reusing them.

Gym | pays for a year, goes twice | Poore saal ki fees bhari aur gaya sirf do din. Itna mehnga selfie point pehli baar dekha hai.
Diet | diet dies at first sight of biryani | Teri diet subah shuru hoti hai aur dopahar ko biryani dekh ke khatam ho jati hai.
Load shedding | checks if neighbours lost power too | Light jaate hi pehle dekhta hai parosiyon ki bhi gayi hai ya nahi. Unki bhi gayi ho to sukoon mil jata hai.
Shaadi | only there for the food | Dulhe ka naam tak nahi pata, lekin khana kab khulega ye waiter se pehle pata hota hai.
CV | claims hardworking, friend wrote it | CV mein likha hai hardworking. Bhai, ye CV bhi tu ne dost se banwayi thi.
Phone | everything full except inbox | Storage full, battery full, bas inbox khaali hai.
Exam | asks for syllabus the night before | Kal paper hai aur aaj group mein pooch raha hai: bhai, syllabus kya hai?
Cricket | coaches from sofa, unfit | TV ke saamne poori team ko running sikhata hai, aur khud do seedhiyan chadh ke saans phool jati hai.
Online shopping | fills cart, never buys | Cart mein pachaas hazaar ka saman hai aur account mein pachaas rupay.
Selfie | takes 40, all the same face | Chalees selfie li, phir bhi achi nahi aayi. Bhai, masla camera ka nahi hai.
Barber | shows actor photo, face unchanged | Naai ko hero ki photo dikhata hai. Wo baal kaat sakta hai, shakal nahi badal sakta.
Group study | studies nothing, eats everything | Group study mein kitab ek bhi nahi khuli, lekin chips ke paanch packet khul gaye."""

prompt_template = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "{request}"),
])


@st.cache_resource
def get_model(api_key: str):
    return init_chat_model(
        model="qwen/qwen3.8-27b",
        model_provider="groq",
        temperature=0.8,
        reasoning_effort="none",
        max_tokens=500,
        api_key=api_key,
    ).bind(response_format={"type": "json_object"})





def get_api_key() -> str | None:
    env_key = os.getenv("GROQ_API_KEY")
    if env_key:
        return env_key
    try:
        return st.secrets["GROQ_API_KEY"]
    except (FileNotFoundError, KeyError, Exception):
        return None


def build_request(topic: str) -> str:
    """Add this topic's earlier roasts so a repeat gets a different joke."""
    used = [
        roast
        for old_topic, _, roast in st.session_state.history
        if old_topic.lower() == topic.lower()
    ][:5]
    if not used:
        return topic
    return (
        f"{topic}\n\nAlready used, so pick a different habit:\n" + "\n".join(used)
    )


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
            prompt_template.format_messages(
                request=build_request(text), level=level
            )
        )
        return json.loads(response.content)["roast"].strip()
    except Exception as exc:
        st.error(f"Groq Error ({type(exc).__name__}): {exc}")
        return ""



def pick_quick_roast(topic: str, level: str) -> str:
    """Pick a handwritten roast, showing every joke before any repeats."""
    jokes = QUICK_ROASTS[topic][level.split()[0]]
    shown = [roast for _, _, roast in st.session_state.history if roast in jokes]
    fewest = min(shown.count(joke) for joke in jokes)
    fresh = [
        joke
        for joke in jokes
        if shown.count(joke) == fewest and joke != st.session_state.last_roast
    ]
    return random.choice(fresh or jokes)


st.set_page_config(page_title="AI Roaster", page_icon="🔥")
st.title("🔥 AI Roaster (Roman Urdu)")

if "history" not in st.session_state:
    st.session_state.history = []
if "last_topic" not in st.session_state:
    st.session_state.last_topic = ""
if "last_roast" not in st.session_state:
    st.session_state.last_roast = ""
if "last_is_quick" not in st.session_state:
    st.session_state.last_is_quick = False

level = st.radio(
    "Spice Level",
    ["Mild (Friendly)", "Spicy (Sarcastic)", "Brutal (No Mercy)"],
    horizontal=True,
    index=2,
)

st.caption("Quick try:")
quick_topics = list(QUICK_ROASTS)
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
    if clicked_topic:
        roast = pick_quick_roast(clicked_topic, level)
    else:
        with st.spinner("Cooking up a roast..."):
            roast = generate_roast(active_topic, level)
    if roast:
        st.session_state.last_is_quick = bool(clicked_topic)
        st.session_state.last_topic = active_topic.strip()
        st.session_state.last_roast = roast
        st.session_state.history.insert(
            0, (st.session_state.last_topic, level.split()[0], roast)
        )

if st.session_state.last_roast:
    st.success(f"**{st.session_state.last_topic}**")
    st.markdown(f"### {st.session_state.last_roast}")
    if st.button("🔄 Roast Again (Different Joke)"):
        if st.session_state.last_is_quick:
            new_roast = pick_quick_roast(st.session_state.last_topic, level)
        else:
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
