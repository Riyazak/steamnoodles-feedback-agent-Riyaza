# SteamNoodles Feedback Agents — Riyaza

This repo implements two agents for **Automated Restaurant Feedback (SteamNoodles)** using a new dataset schema:

- **Agent 1 — Feedback Response Agent**  
  Input: one review text → Output: sentiment *(positive / neutral / negative)* + a short, polite auto‑reply.  
  Uses **OpenAI GPT** if `OPENAI_API_KEY` is set; otherwise falls back to a **local Hugging Face** sentiment model.

- **Agent 2 — Sentiment Visualization Agent**  
  Input: a natural‑language date range (e.g., “last 7 days”, “May 24 to May 25, 2019”, or “all time”).  
  Output: a **line or bar** plot of daily counts by sentiment, saved under `outputs/`.
  
> If you provide a relative range like **“last 7 days”** but the dataset is historical, the agent will reinterpret it **relative to the dataset’s latest date** so you still get a plot for demo.

---

## Project Folder Structure

```
.
├─ data/
│  └─ beyond_flavours.csv         # dataset (Restaurant, Reviewer, Review, Rating, Metadata, Time)
├─ outputs/                       # generated images (gitignored)
├─ new/                          # copies of demo images for GitHub viewing
├─ src/
│  ├─ agents/
│  │  ├─ response_agent.py        # Agent 1 (auto-reply)
│  │  └─ plot_agent.py            # Agent 2 (sentiment plotting)
│  └─ utils/
│     ├─ data_loader.py           # robust CSV loader & cleaning
│     └─ llm.py                   # OpenAI/HF wrapper (sentiment + replies)
├─ .env                           # (optional) OPENAI_API_KEY=...
├─ .gitignore
├─ requirements.txt
├─ README.md
└─ main.py                        # CLI entrypoint
```

---

## Setup

```bash
python -m venv .venv
# Windows PowerShell:
. .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

**Dataset:** place the new CSV at `data/restaurant_reviews.csv` with columns:  
`Restaurant, Reviewer, Review, Rating, Metadata, Time`  
(Example time format: `5/25/2019 15:54`). The loader parses and normalizes:
- `review_text` from **Review**
- `review_dt` from **Time**
- `stars` from **Rating** (1–5) → used for fast sentiment mapping in plots

**OpenAI key (optional):** create `.env` in the project root:
```
OPENAI_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxx
```
If not provided, the project automatically uses a local Hugging Face model.

---

## How to Test Each Agent

> Run these from the project root (same folder as `main.py`) with the virtual environment activated.

### Agent 1 — Feedback Response Agent

```bash
python main.py reply --text "Ambience was nice and the food was quite good."
python main.py reply --text "Service was quick and the ramen was delicious!"
python main.py reply --text "My order arrived cold and took almost 40 minutes."
```

**Expected (examples):**
```
Sentiment: positive
Auto-reply:
Thanks so much for the lovely feedback! We’re thrilled you enjoyed your visit. Hope to serve you again soon at SteamNoodles.

Sentiment: positive
Auto-reply:
Thanks for the kind words! We’re happy you enjoyed the quick service and ramen. See you again soon!

Sentiment: negative
Auto-reply:
We’re really sorry about the delay and temperature. Please DM us your order details so we can make this right and improve your next visit.
```

### Agent 2 — Sentiment Visualization Agent

**Concrete window (bar plot, matches sample dates in the dataset):**
```bash
python main.py plot --csv data/restaurant_reviews.csv --range "May 24 2019 to May 25 2019" --kind bar --out outputs/sentiment_bf_2019.png
```

**All‑time (line plot):**
```bash
python main.py plot --csv data/restaurant_reviews.csv --range "all time" --kind line --out outputs/sentiment_bf_all.png
```

**Relative window (auto‑fallback for historical data):**
```bash
python main.py plot --csv data/restaurant_reviews.csv --range "last 7 days" --out outputs/sentiment_bf_last7.png
```
If the dataset is old, the agent will reinterpret “last 7 days” relative to the **latest date in the file** and still produce a plot.

---

## Notes & Troubleshooting

- **No reviews found:** You picked a window with no data. The error prints the available dataset range; choose a window inside that span or use `--range "all time"`.
- **Performance:** For plotting, the agent maps **star ratings → sentiment** (fast). LLM inference is only used if ratings are missing.
- **Matplotlib not found:** Activate the venv and run `pip install -r requirements.txt`.
- **OpenAI usage:** If `.env` lacks a key or your key is invalid, the code falls back to the local HF model automatically.

---

## Demo Output

Copies of demo images are placed in **`new/`** for GitHub viewing (e.g., `docs/sentiment_bf_all.png`, `new/output.png`).  
Runtime-generated images remain under **`outputs/`** (gitignored by default).


## Details

**Name:** Riyaza Kuthubdeen

**University:** University of Moratuwa   

**Year:** 4th year
