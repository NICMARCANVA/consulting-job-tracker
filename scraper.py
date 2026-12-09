import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote_plus
import requests
from google import genai

SERPAPI_KEY = os.environ["SERPAPI_KEY"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
JOBS_FILE = DATA_DIR / "jobs.json"
META_FILE = DATA_DIR / "meta.json"

PROFILE = """
EY Business Consulting PMU experience, capital project controls & Earned Value Management (EVM),
financial modelling, public procurement, architecture background, and an MBA in Construction Management (NICMAR).
Preferred locations: Bengaluru, Chennai, Kochi (South India) or Remote India.
Target firms: MBB (McKinsey, BCG, Bain), Big Four (EY, Deloitte, PwC, KPMG), and infrastructure advisory firms.
"""

SEARCH_QUERIES = [
    '(McKinsey OR BCG OR Bain) ("Infrastructure" OR "Capital Projects" OR "Public Sector" OR "PMO") India',
    '(Deloitte OR PwC OR KPMG OR EY OR AECOM OR Jacobs OR Turner) ("PMU" OR "Project Controls" OR "Infrastructure Advisory") (Bengaluru OR Chennai OR Kochi OR Remote)',
    '("Capital Projects" OR "Smart City" OR "Construction Management" OR "EVM") Consultant (Bengaluru OR Chennai OR Kochi)',
]

client = genai.Client(api_key=GEMINI_API_KEY)


def fetch_jobs(query: str) -> list[dict]:
    resp = requests.get(
        "https://serpapi.com/search.json",
        params={
            "engine": "google_jobs",
            "q": query,
            "gl": "in",
            "hl": "en",
            "chips": "date_posted:3days",
            "api_key": SERPAPI_KEY,
        },
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json().get("jobs_results", [])


def make_id(company: str, title: str, location: str) -> str:
    raw = f"{company}|{title}|{location}".lower().strip()
    return hashlib.sha1(raw.encode()).hexdigest()[:12]


def classify_location(loc: str) -> str:
    low = loc.lower()
    if "remote" in low or "anywhere" in low:
        return "remote"
    if any(c in low for c in ["bengaluru", "bangalore", "chennai", "kochi", "cochin", "hyderabad", "kerala", "tamil nadu", "karnataka"]):
        return "south"
    return "other"


def classify_firm(company: str) -> str:
    low = company.lower()
    if any(k in low for k in ["mckinsey", "bcg", "boston consulting", "bain"]):
        return "MBB"
    if any(k in low for k in ["ey", "ernst", "deloitte", "pwc", "pricewaterhouse", "kpmg"]):
        return "Big Four"
    return "Infra Advisory"


def score_job(job: dict) -> dict:
    prompt = f"""
Evaluate this consulting job opening against the candidate profile below.
Return ONLY valid JSON with these exact keys:
- score: integer 0-100
- fit: "strong" (75-100), "good" (60-74), "tweak" (45-59), or "stretch" (<45)
- level: short seniority label (e.g., "Senior Consultant", "Associate", "Manager")
- why: array of 2-3 concise bullet strings explaining fit
- gaps: array of 1-2 concise bullet strings on gaps
- tweaks: array of 2 concise bullet strings on resume adjustments
- coverSubject: concise email/application subject line
- coverLetter: tailored 140-word cover letter ready to paste

Candidate Profile:
{PROFILE}

Job Opening:
Title: {job.get('title')}
Company: {job.get('company_name')}
Location: {job.get('location')}
Description: {job.get('description', '')[:3500]}
"""
    res = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config={"response_mime_type": "application/json"},
    )
    return json.loads(res.text)


def build_referrals(company: str, location: str) -> dict:
    city = location.split(",")[0].strip()
    q1 = quote_plus(f"{company} {city} infrastructure OR consulting")
    q2 = quote_plus(f"{company} NICMAR OR SCMS")
    return {
        "who": f"Reach out to a 2nd-degree consultant in {company}'s {city} practice or a NICMAR/SCMS alumnus.",
        "searches": [
            {"label": f"{company} team in {city}", "url": f"https://www.linkedin.com/search/results/people/?keywords={q1}"},
            {"label": f"NICMAR / SCMS alumni at {company}", "url": f"https://www.linkedin.com/search/results/people/?keywords={q2}"},
        ],
    }


def main():
    today_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    existing = {}
    if JOBS_FILE.exists():
        for j in json.loads(JOBS_FILE.read_text(encoding="utf-8")):
            existing[j["id"]] = j

    seen_ids = set()
    new_count = 0

    for query in SEARCH_QUERIES:
        try:
            results = fetch_jobs(query)
        except Exception as e:
            print(f"Search failed for {query}: {e}")
            continue

        for item in results[:8]:
            title = item.get("title", "").strip()
            company = item.get("company_name", "").strip()
            location = item.get("location", "India").strip()
            if not title or not company:
                continue

            jid = make_id(company, title, location)
            seen_ids.add(jid)

            if jid in existing:
                existing[jid]["verified"] = today_iso
                existing[jid]["status"] = "open"
                continue

            apply_options = item.get("apply_options") or []
            apply_url = apply_options[0].get("link", "") if apply_options else ""
            apply_name = apply_options[0].get("title", "careers site") if apply_options else "careers site"

            try:
                ai = score_job(item)
            except Exception as e:
                print(f"Scoring failed for {company} - {title}: {e}")
                continue

            existing[jid] = {
                "id": jid,
                "title": title,
                "short": title[:42],
                "company": company,
                "firmType": classify_firm(company),
                "location": location,
                "locPref": classify_location(location),
                "level": ai.get("level", ""),
                "score": ai.get("score", 50),
                "fit": ai.get("fit", "tweak"),
                "status": "open",
                "firstSeen": today_iso,
                "verified": today_iso,
                "posted": item.get("detected_extensions", {}).get("posted_at", "Recently"),
                "sourceName": item.get("via", "Google Jobs"),
                "jobId": item.get("job_id", "")[:14],
                "applyUrl": apply_url,
                "applyName": apply_name,
                "why": ai.get("why", []),
                "gaps": ai.get("gaps", []),
                "tweaks": ai.get("tweaks", []),
                "referral": build_referrals(company, location),
                "coverSubject": ai.get("coverSubject", ""),
                "coverLetter": ai.get("coverLetter", ""),
            }
            new_count += 1

    all_jobs = sorted(existing.values(), key=lambda x: x.get("score", 0), reverse=True)
    JOBS_FILE.write_text(json.dumps(all_jobs, indent=2, ensure_ascii=False), encoding="utf-8")

    top_open = [j for j in all_jobs if j.get("status") == "open"][:3]
    brief_items = [
        f"{new_count} new role(s) added today; {len(all_jobs)} total tracked.",
        *[f"Top match ({j['score']}): {j['company']} — {j['title']} ({j['location']})" for j in top_open],
    ]
    META_FILE.write_text(
        json.dumps(
            {
                "lastRun": today_iso,
                "schedule": "Auto-runs daily at 8:30 AM IST",
                "brief": {"headline": "Today's brief", "date": today_iso, "items": brief_items},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Done. Added {new_count} new jobs.")


if __name__ == "__main__":
    main()
