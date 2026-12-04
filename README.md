# Job Trend Radar

Upload your resume and name a role. The app pulls live job postings for it, works out which skills they ask for, and shows the ones your resume is missing.

An early project (August 2025), built with Streamlit, Gemini and the JSearch jobs API by Lohith Pasumarthi and [renoschubert](https://github.com/renoschubert).

## Run it

Needs Python 3.10 or newer and a Gemini API key. The JSearch key is optional and only used for live postings.

```bash
pip install -r requirements.txt
```

Put your keys in a `.env` file:

```
GOOGLE_API_KEY=your_gemini_api_key
JSEARCH_API_KEY=your_jsearch_api_key
```

```bash
streamlit run app_clean.py
```

Then upload a resume (PDF, DOCX or TXT), type a role such as "Data Scientist", and press Analyze. You can export the result as PDF or CSV.

## Code

| File | What it does |
|---|---|
| `app_clean.py` | the Streamlit app |
| `skill_pipeline_simple.py` | reads the resume and extracts skills |
| `jobs_api.py` | fetches postings |
| `utils/` | model calls, skill matching, skill-name clean-up |
