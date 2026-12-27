from fastapi import FastAPI
import spacy
import en_core_web_sm
import gradio

from app.chat import chat_demo

app = FastAPI()
nlp = en_core_web_sm.load()

@app.get("/")
async def root():
    return "Navigate to /ui for the NER and chat apps"


def process_text(user_text: str) -> str:
    doc = nlp(user_text.strip("\n"))
    ner_str = ""
    if not doc.ents or not len(doc.ents):
        ner_str = "Found 0 entities"
    for ent in doc.ents:
        ner_str += ent.text + " - " + ent.label_ + "\n"

    return ner_str

ner_demo = gradio.Interface(
    fn=process_text,
    inputs=gradio.Textbox(
        label="Enter your text", 
        placeholder="Type something here...",
        lines=3
    ),
    outputs=gradio.Textbox(label="Output"),
    flagging_mode="never",
    title="NER app",
    description="Instructions: Enter your text in the box below and click Submit to see the result.",
)

demo = gradio.TabbedInterface([ner_demo, chat_demo], ["NER", "Chat"])

app = gradio.mount_gradio_app(app, demo, path="/ui")

