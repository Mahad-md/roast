import os
from functools import lru_cache
from pathlib import Path

import gradio as gr
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import PromptTemplate

load_dotenv(Path(__file__).with_name(".env"))

MAX_WORD_LENGTH = 50

prompt_template = PromptTemplate.from_template(
    "You are a witty, funny roaster. Given the single word below, roast it"
    " sarcastically in Roman Urdu in 1 to 2 punchy lines.\n\nWord: {input_text}"
)


@lru_cache(maxsize=1)
def get_model():
    return init_chat_model(
        model="openai/gpt-oss-120b",
        model_provider="groq",
        temperature=1,
    )


def generate_roast(input_text: str) -> str:
    word = (input_text or "").strip()
    if not word:
        raise gr.Error("Please enter a word first.", print_exception=False)
    if len(word.split()) > 1:
        raise gr.Error("Please enter only one word.", print_exception=False)
    if len(word) > MAX_WORD_LENGTH:
        raise gr.Error(
            f"Please keep the word under {MAX_WORD_LENGTH + 1} characters.",
            print_exception=False,
        )
    if not os.getenv("GROQ_API_KEY"):
        raise gr.Error(
            "GROQ_API_KEY is missing. Add it to .env and restart the app.",
            print_exception=False,
        )

    try:
        response = get_model().invoke(prompt_template.format(input_text=word))
    except Exception as exc:
        # Full details go to the terminal; the page shows a short message.
        print(f"Model request failed: {type(exc).__name__}: {exc}")
        raise gr.Error(
            "Could not get a roast from Groq. Check the terminal for details.",
            print_exception=False,
        ) from exc
    return response.text


demo = gr.Interface(
    fn=generate_roast,
    inputs=gr.Textbox(label="Enter One Word", placeholder="e.g., flower"),
    outputs=gr.Textbox(label="Roman Urdu Roast"),
    title="AI Word Roaster (Roman Urdu)",
)

if __name__ == "__main__":
    demo.launch()
