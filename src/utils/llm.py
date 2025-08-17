import os
from typing import List
from dotenv import load_dotenv

# Load .env and override any stale shell vars
load_dotenv(override=True)
OPENAI_KEY = os.getenv("OPENAI_API_KEY", "").strip()


class SentimentAndReplyLLM:
    """
    - Uses OpenAI via langchain-openai if OPENAI_API_KEY is present and valid
    - Otherwise uses a local Hugging Face transformers pipeline
    - Provides:
        * classify_sentiment(text) -> 'positive' | 'neutral' | 'negative'
        * classify_series(texts, batch_size=32) -> List[str]
        * craft_reply(text, sentiment) -> str
    """
    def __init__(self):
        self.use_openai = bool(OPENAI_KEY)
        self.chat = None
        self.sentiment_pipe = None
        self.neutral_floor = 0.45  # heuristic threshold for neutrality in HF path

        if self.use_openai:
            try:
                from langchain_openai import ChatOpenAI
                # Pass the API key explicitly to avoid relying on shell env
                self.chat = ChatOpenAI(
                    model="gpt-4o-mini",
                    temperature=0.2,
                    api_key=OPENAI_KEY,
                )
            except Exception:
                # Any import/config issue -> fallback to HF
                self.use_openai = False
                self._init_hf()
        else:
            self._init_hf()

    def _init_hf(self):
        from transformers import pipeline
        # Explicit model to avoid the "no model specified" warning
        self.sentiment_pipe = pipeline(
            "sentiment-analysis",
            model="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
            device=-1  # CPU
        )

    # ---------- Sentiment ----------
    def classify_sentiment(self, text: str) -> str:
        if self.use_openai and self.chat is not None:
            try:
                prompt = (
                    "Classify the restaurant review strictly as one of: positive, negative, or neutral.\n"
                    f"Review: {text}\n"
                    "Answer with one word only."
                )
                result = self.chat.invoke(prompt)
                label = (result.content or "").strip().lower()
                if "pos" in label:
                    return "positive"
                if "neg" in label:
                    return "negative"
                return "neutral"
            except Exception:
                # Safe fallback on any OpenAI error (e.g., 401 invalid key)
                self.use_openai = False
                if self.sentiment_pipe is None:
                    self._init_hf()
        # Local HF path
        pred = self.sentiment_pipe(text[:512])[0]  # truncate just in case
        label = pred["label"].lower()
        score = float(pred.get("score", 0.0))
        if label.startswith("pos"):
            return "positive" if score >= self.neutral_floor else "neutral"
        else:
            return "negative" if score >= self.neutral_floor else "neutral"

    def classify_series(self, texts: List[str], batch_size: int = 32) -> List[str]:
        if self.use_openai and self.chat is not None:
            # Keep it simple; classify one by one (lets classify_sentiment handle fallback)
            out = []
            for t in texts:
                out.append(self.classify_sentiment(t))
            return out

        # HF batched inference on CPU
        labels: List[str] = []
        for i in range(0, len(texts), batch_size):
            chunk = [t[:512] for t in texts[i:i+batch_size]]
            preds = self.sentiment_pipe(chunk)
            for p in preds:
                label = p["label"].lower()
                score = float(p.get("score", 0.0))
                if label.startswith("pos"):
                    labels.append("positive" if score >= self.neutral_floor else "neutral")
                else:
                    labels.append("negative" if score >= self.neutral_floor else "neutral")
        return labels

    # ---------- Reply ----------
    def craft_reply(self, text: str, sentiment: str) -> str:
        if self.use_openai and self.chat is not None:
            try:
                prompt = f"""
You are SteamNoodles' friendly support agent. The review sentiment is {sentiment}.
Write a short, polite, personalized reply (2–3 sentences). If negative, apologize and offer to make it right;
if neutral, thank and invite suggestions; if positive, appreciate and invite them back. Keep the tone warm and concise.
Review: "{text}"
""".strip()
                result = self.chat.invoke(prompt)
                return (result.content or "").strip()
            except Exception:
                # Fallback to local template replies
                self.use_openai = False
                if self.sentiment_pipe is None:
                    self._init_hf()

        # Offline template replies (HF or no key)
        text_snip = (text[:150] + "…") if len(text) > 160 else text
        if sentiment == "positive":
            return ("Thanks so much for the lovely feedback! We’re thrilled you enjoyed your visit. "
                    "Hope to serve you again soon at SteamNoodles. "
                    f"({text_snip})")
        elif sentiment == "negative":
            return ("Sorry to hear about your experience — we take this seriously. "
                    "Please DM us with details so we can make it right on your next visit. "
                    f"({text_snip})")
        else:
            return ("Thank you for sharing your thoughts. We’re always improving — "
                    "any suggestions are welcome, and we hope to see you again. "
                    f"({text_snip})")
