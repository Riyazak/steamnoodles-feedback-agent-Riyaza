import pandas as pd

def _clean_text_series(s: pd.Series) -> pd.Series:
    s = s.astype(str)
    try:
        s = s.apply(lambda x: x.encode('latin1', 'ignore').decode('utf-8', 'ignore'))
    except Exception:
        pass
    return s.str.replace(r'\s+', ' ', regex=True).str.strip()

def load_reviews(csv_path: str) -> pd.DataFrame:
    # Robust read with encoding fallback
    df = None
    for enc in ["utf-8", "ISO-8859-1", "cp1252"]:
        try:
            df = pd.read_csv(csv_path, encoding=enc, on_bad_lines="skip")
            break
        except Exception:
            pass
    if df is None:
        raise RuntimeError("Could not read CSV with utf-8/ISO-8859-1/cp1252.")

    lower = {c.lower(): c for c in df.columns}

    # --- Review text column ---
    review_col = None
    for key in ["review", "review text", "text", "review_text"]:
        if key in lower:
            review_col = lower[key]
            break
    if review_col is None:
        cand = [c for c in df.columns if "review" in c.lower() and "time" not in c.lower() and "date" not in c.lower()]
        if cand:
            review_col = cand[0]
    if review_col is None:
        raise ValueError(f"Couldn't find the review text column. Found: {list(df.columns)}")

    # --- Time column ---
    time_col = None
    for key in ["time", "date", "review_time", "timestamp"]:
        if key in lower:
            time_col = lower[key]
            break

    # --- Rating column ---
    rating_col = None
    for key in ["rating", "stars", "star rating"]:
        if key in lower:
            rating_col = lower[key]
            break

    # Clean text
    df[review_col] = _clean_text_series(df[review_col])

    # Parse datetime (supports formats like "5/25/2019 15:54")
    if time_col is not None:
        df["review_dt"] = pd.to_datetime(df[time_col], errors="coerce", infer_datetime_format=True)
        # If your dataset is day-first (e.g., 25/5/2019), you can switch to:
        # df["review_dt"] = pd.to_datetime(df[time_col], errors="coerce", dayfirst=True)
    else:
        df["review_dt"] = pd.NaT

    # Normalize rating to numeric stars (handles "5" or "5 stars")
    if rating_col is not None:
        stars = df[rating_col].astype(str).str.extract(r"(\d+\.?\d*)", expand=False)
        df["stars"] = pd.to_numeric(stars, errors="coerce")
    else:
        df["stars"] = pd.NA

    # Standardized output for the rest of the app
    out = df.rename(columns={review_col: "review_text"})
    keep = ["review_text", "review_dt", "stars"]

    # Keep helpful extras if present
    for extra in ["Restaurant", "Reviewer", "Metadata"]:
        if extra in out.columns and extra not in keep:
            keep.append(extra)

    return out[keep]
