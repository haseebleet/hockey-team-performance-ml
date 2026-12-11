"""
01_scrape_hockey_data.py
------------------------
Scrapes historical hockey team-season statistics from Scrape This Site
(https://www.scrapethissite.com/pages/forms/) and saves an unchanged raw CSV
copy along with collection metadata.

Group Members (BSEFall23 - Data Science):
- bsef23m524 Muhammad Haseeb
- bsef23m526 Abdullah
- bsef23m542 Muhammad Usman Tariq
- bsef23m546 Muhammad Zubair
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import time

from bs4 import BeautifulSoup
import pandas as pd
import requests


BASE_URL = "https://www.scrapethissite.com/pages/forms/"
DATA_DIR = Path(__file__).resolve().parent / "data"
RAW_CSV_PATH = DATA_DIR / "hockey_teams_raw.csv"
METADATA_PATH = DATA_DIR / "scrape_metadata.json"


def parse_number(value: str, as_int: bool = False):
    """Convert scraped cell text to int/float, preserving blank cells as None."""
    cleaned = value.strip()
    if cleaned == "":
        return None
    return int(cleaned) if as_int else float(cleaned)


def scrape_hockey_teams(per_page: int = 100, delay_seconds: float = 0.3) -> tuple[pd.DataFrame, int]:
    """Scrape all paginated hockey team-season rows from Scrape This Site."""
    records = []
    page_num = 1
    headers = {
        "User-Agent": "BSEFall23-DataScience-Project/1.0 (Educational Web Scraping)"
    }

    while True:
        params = {"page_num": page_num, "per_page": per_page}
        response = requests.get(BASE_URL, params=params, headers=headers, timeout=30)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")
        rows = soup.select("tr.team")
        if not rows:
            break

        for row in rows:
            records.append(
                {
                    "Team Name": row.select_one("td.name").get_text(strip=True),
                    "Year": parse_number(row.select_one("td.year").get_text(strip=True), as_int=True),
                    "Wins": parse_number(row.select_one("td.wins").get_text(strip=True), as_int=True),
                    "Losses": parse_number(row.select_one("td.losses").get_text(strip=True), as_int=True),
                    "OT Losses": parse_number(row.select_one("td.ot-losses").get_text(strip=True), as_int=True),
                    "Win %": parse_number(row.select_one("td.pct").get_text(strip=True), as_int=False),
                    "GF": parse_number(row.select_one("td.gf").get_text(strip=True), as_int=True),
                    "GA": parse_number(row.select_one("td.ga").get_text(strip=True), as_int=True),
                    "+/-": parse_number(row.select_one("td.diff").get_text(strip=True), as_int=True),
                }
            )

        print(f"Scraped page {page_num}: {len(rows)} rows (total so far: {len(records)})")
        page_num += 1
        time.sleep(delay_seconds)

    df = pd.DataFrame(records)
    return df, page_num - 1


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    collection_time = datetime.now(timezone.utc)

    print(f"Starting scrape from {BASE_URL} ...")
    df, pages_scraped = scrape_hockey_teams(per_page=100)

    # Save raw dataset without modifying any scraped values
    df.to_csv(RAW_CSV_PATH, index=False)

    metadata = {
        "project_title": "Hockey Team Performance Analysis and Prediction Using Web Scraping and Machine Learning",
        "source_url": BASE_URL,
        "collection_date": collection_time.strftime("%Y-%m-%d"),
        "collection_timestamp_utc": collection_time.isoformat(),
        "pages_scraped": pages_scraped,
        "total_records": int(len(df)),
        "columns": list(df.columns),
        "year_range": [int(df["Year"].min()), int(df["Year"].max())],
        "raw_file": str(RAW_CSV_PATH.name),
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\nScraping complete!")
    print(f"Total records scraped : {len(df)}")
    print(f"Year range            : {df['Year'].min()} - {df['Year'].max()}")
    print(f"Raw CSV saved to      : {RAW_CSV_PATH}")
    print(f"Metadata saved to     : {METADATA_PATH}")


if __name__ == "__main__":
    main()
