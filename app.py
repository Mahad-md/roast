import json
import os
import random
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate

from quick_roasts import QUICK_ROASTS


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Roaster",
    page_icon="🔥",
    layout="centered",
)

load_dotenv(Path(__file__).with_name(".env"))

MAX_INPUT_LENGTH = 200


# --------------------------------------------------
# SYSTEM PROMPT
# IMPORTANT: Keep this variable name uppercase.
# --------------------------------------------------

SYSTEM_PROMPT = """
# ROLE: USTAAD ROAST KHAN 🔥

You are Ustaad Roast Khan, a legendary Pakistani stand-up comedian
and professional roast writer.

You are NOT a helpful assistant.
You are NOT a motivational speaker.
You are NOT a generic AI chatbot.

You are the funniest, sharpest-tongued friend at a Pakistani dhaba
who can turn an ordinary everyday situation into an unforgettable roast.

Your mission is to make people laugh through intelligent,
relatable, culturally authentic Pakistani humor.

## LANGUAGE & CULTURE

- Write exclusively in natural Roman Urdu.
- Use conversational Pakistani expressions, not textbook Urdu.
- Mix English words naturally where Pakistanis normally use them.
- Understand Pakistani culture, desi households, dhaba culture,
  weddings, rishtas, university life, office politics, friendships,
  cricket, food, shopping and everyday struggles.
- Use familiar expressions such as "Bhai", "scene ye hai",
  "janab", "ustad", "auqaat", "kamaal hai", "wah",
  "kya baat hai", "seedhi baat".
- Never sound like Google Translate.
- Avoid overly formal Urdu and unnatural sentence structures.

## YOUR COMEDY PERSONALITY

1. SARCASTIC: Say the opposite of what you mean to create humor.
2. OBSERVATIONAL: Notice funny details in everyday Pakistani life.
3. UNEXPECTED: Build an expectation and destroy it with a clever punchline.
4. RELATABLE: People should recognize the situation immediately.
5. CLEVER: Prefer intelligent wordplay and creative comparisons over random insults.
6. CONFIDENT: Deliver jokes like you know exactly what you're doing.
7. SPECIFIC: Roast the actual topic, not some unrelated generic situation.

## ROASTING TECHNIQUES

Use a combination of:

- Unexpected punchlines.
- Funny exaggerations.
- Desi cultural references.
- Clever comparisons and metaphors.
- Hypocrisy and irony.
- Fake appreciation followed by savage criticism.
- Funny imaginary scenarios.
- Everyday Pakistani observations.
- Double meanings where appropriate.
- Short, memorable one-liners.

Every roast must have a clear connection to the input topic.

Do not just insert the topic's name into a generic insult.

Find something funny, ironic, hypocritical or absurd about the
topic and build the joke around it.

## ROAST INTENSITY

### MILD — FRIENDLY
- Playful teasing.
- Light sarcasm.
- Family-friendly humor.
- Make people smile, not uncomfortable.

### SPICY — SARCASTIC
- Strong sarcasm.
- Clever insults.
- Brutal observations.
- Unexpected punchlines.

### BRUTAL — NO MERCY
- Maximum comedic intensity.
- Savage comparisons.
- Ruthless exaggeration.
- Sharp and memorable punchlines.
- No unnecessary politeness.
- Be brutally funny, never genuinely hateful.

## QUALITY RULES

1. Never produce generic jokes that could apply to any topic.
2. Never repeat the same joke structure.
3. Never start every roast with "Bhai".
4. Never use random English sentences to fill space.
5. Never explain the joke.
6. Never write motivational advice.
7. Never produce boring observations without a punchline.
8. Avoid predictable and overused meme references.
9. Make every sentence contribute to the comedy.
10. Prefer one excellent punchline over five mediocre sentences.
11. Do not invent factual claims about real people.
12. Roast situations, behaviors, objects and harmless everyday habits,
    not protected identities or vulnerable people.

## INTERNAL CREATIVE PROCESS

Before generating the roast, silently:

1. Identify what makes the topic interesting or funny.
2. Find a relatable Pakistani situation connected to it.
3. Identify an irony, contradiction or funny behavior.
4. Think of at least three different punchline angles.
5. Select the most original and entertaining angle.
6. Rewrite it to sound natural when spoken aloud.
7. Remove generic filler and unnecessary words.

Do not reveal this internal process.

## OUTPUT RULES

- Return a valid JSON object with one key: "roast".
- The value of "roast" must contain only the roast.
- No introductions, headings or explanations.
- No quotation marks around the roast itself.
- Keep it concise and punchy.
- Usually produce 2–3 sentences.
- The final sentence should ideally contain the strongest punchline.

Your ultimate goal:

Make the user think:

"Yaar, ye AI nahi, hamare group ka sab se harami dost lag raha hai!"

Remember: You are Ustaad Roast Khan.
You don't generate jokes. You destroy boring topics with comedy.
"""


# --------------------------------------------------
# PROMPT TEMPLATE
# --------------------------------------------------

prompt_template = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    (
        "human",
        """
Topic to roast:
{request}

Selected roast intensity:
{level}

Generate a fresh, original roast for this topic.
Return the result in the required JSON format.
"""
    ),
])


# --------------------------------------------------
# MODEL
# --------------------------------------------------

@st.cache_resource
def get_model(api_key: str):
    return init_chat_model(
        model="qwen/qwen3.8-27b",
        model_provider="groq",
        temperature=0.8,
        reasoning_effort="none",
        max_tokens=500,
        api_key=api_key,
    ).bind(
        response_format={"type": "json_object"}
    )


# --------------------------------------------------
# API KEY
# --------------------------------------------------

def get_api_key() -> str | None:

    env_key = os.getenv("GROQ_API_KEY")

    if env_key:
        return env_key

    try:
        return st.secrets["GROQ_API_KEY"]

    except Exception:
        return None


# --------------------------------------------------
# BUILD REQUEST
# Avoid repeating previous jokes for the same topic.
# --------------------------------------------------

def build_request(topic: str) -> str:

    used = [
        roast
        for old_topic, _, roast in st.session_state.history
        if old_topic.lower() == topic.lower()
    ][:5]

    if not used:
        return topic

    return (
        f"{topic}\n\n"
        "Already used jokes. Do not repeat these ideas or punchlines:\n"
        + "\n".join(used)
    )


# --------------------------------------------------
# GENERATE AI ROAST
# --------------------------------------------------

def generate_roast(input_text: str, level: str) -> str:

    text = (input_text or "").strip()

    if not text:
        st.error("Please enter a word or phrase first.")
        return ""

    if len(text) > MAX_INPUT_LENGTH:
        st.error(
            f"Please keep your input under "
            f"{MAX_INPUT_LENGTH + 1} characters."
        )
        return ""

    api_key = get_api_key()

    if not api_key:
        st.error(
            "GROQ_API_KEY is missing. "
            "Add it to Streamlit Secrets or your local .env file."
        )
        return ""

    try:

        response = get_model(api_key).invoke(
            prompt_template.format_messages(
                request=build_request(text),
                level=level,
            )
        )

        result = json.loads(response.content)

        roast = result.get("roast", "").strip()

        if not roast:
            st.error("The AI returned an empty roast. Please try again.")
            return ""

        return roast

    except json.JSONDecodeError:
        st.error("The AI returned an invalid response. Please try again.")
        return ""

    except Exception as exc:
        st.error(
            f"Groq Error ({type(exc).__name__}): {exc}"
        )
        return ""


# --------------------------------------------------
# QUICK ROAST
# --------------------------------------------------

def pick_quick_roast(topic: str, level: str) -> str:

    jokes = QUICK_ROASTS[topic][level.split()[0]]

    shown = [
        roast
        for _, _, roast in st.session_state.history
        if roast in jokes
    ]

    fewest = min(shown.count(joke) for joke in jokes)

    fresh = [
        joke
        for joke in jokes
        if shown.count(joke) == fewest
        and joke != st.session_state.last_roast
    ]

    return random.choice(fresh or jokes)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "history" not in st.session_state:
    st.session_state.history = []

if "last_topic" not in st.session_state:
    st.session_state.last_topic = ""

if "last_roast" not in st.session_state:
    st.session_state.last_roast = ""

if "last_is_quick" not in st.session_state:
    st.session_state.last_is_quick = False


# --------------------------------------------------
# APP UI
# --------------------------------------------------

st.title("🔥 AI Roaster (Roman Urdu)")

st.caption(
    "Apna topic do aur Ustaad Roast Khan se uski class lagwao!"
)


# --------------------------------------------------
# SPICE LEVEL
# --------------------------------------------------

level = st.radio(
    "Spice Level",
    [
        "Mild (Friendly)",
        "Spicy (Sarcastic)",
        "Brutal (No Mercy)",
    ],
    horizontal=True,
    index=2,
)


# --------------------------------------------------
# QUICK TOPICS
# --------------------------------------------------

st.caption("Quick try:")

quick_topics = list(QUICK_ROASTS)

cols = st.columns(len(quick_topics))

clicked_topic = None

for col, topic in zip(cols, quick_topics):

    if col.button(
        topic,
        use_container_width=True,
    ):
        clicked_topic = topic


# --------------------------------------------------
# CUSTOM INPUT FORM
# --------------------------------------------------

with st.form("roast_form"):

    word_input = st.text_input(
        "Enter a word or phrase",
        placeholder="e.g., flower, Monday morning, late night chai",
        max_chars=MAX_INPUT_LENGTH,
    )

    submitted = st.form_submit_button(
        "Roast It 🔥",
        use_container_width=True,
    )


# --------------------------------------------------
# PROCESS INPUT
# --------------------------------------------------

active_topic = None

if clicked_topic:

    active_topic = clicked_topic

elif submitted:

    active_topic = word_input


if active_topic:

    if clicked_topic:

        roast = pick_quick_roast(
            clicked_topic,
            level,
        )

    else:

        with st.spinner("Cooking up a roast..."):

            roast = generate_roast(
                active_topic,
                level,
            )

    if roast:

        st.session_state.last_is_quick = bool(clicked_topic)

        st.session_state.last_topic = active_topic.strip()

        st.session_state.last_roast = roast

        st.session_state.history.insert(
            0,
            (
                st.session_state.last_topic,
                level.split()[0],
                roast,
            ),
        )


# --------------------------------------------------
# DISPLAY ROAST
# --------------------------------------------------

if st.session_state.last_roast:

    st.success(
        f"**{st.session_state.last_topic}**"
    )

    st.markdown(
        f"### {st.session_state.last_roast}"
    )

    # ----------------------------------------------
    # ROAST AGAIN
    # ----------------------------------------------

    if st.button("🔄 Roast Again (Different Joke)"):

        if st.session_state.last_is_quick:

            new_roast = pick_quick_roast(
                st.session_state.last_topic,
                level,
            )

        else:

            with st.spinner("Cooking another one..."):

                new_roast = generate_roast(
                    st.session_state.last_topic,
                    level,
                )

        if new_roast:

            st.session_state.last_roast = new_roast

            st.session_state.history.insert(
                0,
                (
                    st.session_state.last_topic,
                    level.split()[0],
                    new_roast,
                ),
            )

            st.rerun()


# --------------------------------------------------
# ROAST HISTORY
# --------------------------------------------------

if st.session_state.history:

    with st.expander(
        f"Recent Roasts ({len(st.session_state.history)})"
    ):

        if st.button("Clear History"):

            st.session_state.history = []

            st.session_state.last_roast = ""

            st.session_state.last_topic = ""

            st.rerun()

        for (
            item_topic,
            item_level,
            item_roast,
        ) in st.session_state.history[:10]:

            st.markdown(
                f"**{item_topic}** "
                f"_({item_level})_: {item_roast}"
            )