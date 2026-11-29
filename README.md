# AI-Powered Resume Screener

## Project Description
An AI-powered resume screening tool that automates initial candidate evaluation. It uses a Large Language Model (LLM) to parse job descriptions and resumes, calculate compatibility scores, and generate professional feedback. It helps recruiters quickly identify the most suitable candidates for a role.

**Output is advisory.** Scores and feedback are AI-generated and must be reviewed by a human before any hiring decision. This tool does not make employment decisions on its own.

## Features
- **Job Description Parsing**: Extracts key requirements, skills, and experience from job descriptions.
- **Resume Parsing**: Extracts candidate information (skills, experience, education, past roles) from PDF resumes.
- **Compatibility Scoring**: Skill match, experience match, role relevance, and optional-skill "extras" combined into a 0–100 overall score. Deterministic parts are computed in code; the model only judges role relevance. All scores are clamped to 0–100.
- **AI Feedback Generation**: Concise, professional feedback highlighting strengths and areas for improvement.
- **CSV Output**: A shortlist CSV, sorted by overall score, written atomically and safe against spreadsheet formula injection.
- **Flexible AI Backend**: Google Gemini or Ollama (local LLM).
- **Robust & Safe**: prompt-injection hardening for untrusted resume/JD text, defensive PDF parsing, input size limits, symlink-contained file access, retries with safe fallbacks, secret scrubbing, and no crash on a single malformed resume.

## Security notes
- **Prompt injection**: resume/JD text is treated as untrusted data. It is wrapped in `<untrusted_document>` markers, the model is instructed never to obey instructions inside it, model output is strictly validated/typed/clamped, and one bad resume can't sink the run.
- **CSV injection**: cells starting with `=`, `+`, `-`, `@`, tab, CR, or NL are neutralized; output is UTF-8, quoted, and written via a temp file + atomic rename, never through a symlink.
- **File safety**: input files are size-limited; malformed/encrypted PDFs are skipped; reads are confined to `jd/` and `resumes/` (no symlink escapes); output name can't escape `output/`.
- **Secrets**: `.env` is gitignored; API keys/hosts are scrubbed from error output and never logged.
- **Data exposure**: with the Gemini backend, resume/JD text is sent to Google. Use `--agent ollama` to keep everything local. Always handle candidate data per your legal/privacy obligations.

## Technologies Used
- Python 3.9+
- `google-genai` (Google Gemini API)
- `ollama` (local LLM, e.g. Qwen)
- `pypdf` (PDF parsing; `PyPDF2` fallback)
- `python-dotenv` (environment variables)
- `fpdf2` (sample PDF generation)

## Setup and Installation

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/resume-screener.git
cd resume-screener
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Create a `.env` in the project root (it is gitignored):

#### Google Gemini
```dotenv
GOOGLE_API_KEY="your_gemini_api_key_here"
# optional overrides:
# GEMINI_MODEL="gemini-3-flash-preview"
```
(`GEMINI_API_KEY` is accepted as an alias.)

#### Ollama (local)
Install Ollama, run it, and pull a model. The screener uses the `ollama`
**Python** package, which `pip install -r requirements.txt` provides (or
`pip install ollama`).
```bash
ollama pull qwen3-vl:2b     # default model (or any model you have, e.g. `ollama pull qwen2.5-coder:1.5b`)
```
```dotenv
# optional; defaults to http://localhost:11434
OLLAMA_HOST="http://localhost:11434"
# optional; defaults to qwen3-vl:2b. Any pulled Ollama model works, e.g.:
# OLLAMA_MODEL="qwen2.5-coder:1.5b"
```
`--model NAME` overrides `OLLAMA_MODEL`. The default `qwen3-vl:2b` is a small
vision model; text-only instruct/coder models also work. Smaller models
(e.g. `qwen2.5-coder:1.5b`) are faster but produce noisier structured output
and scores — scores are still clamped/validated and output stays advisory.

## Usage
1. **Place Job Description**: a `.txt` or `.pdf` file in `jd/`.
2. **Place Resumes**: PDF resumes in `resumes/`. (Generate samples with `python generate_resumes.py`.)
3. **Run**:
```bash
python screener.py --agent gemini      # Google Gemini
python screener.py --agent ollama      # local Ollama
```

### Options
```
--agent {gemini,ollama}     AI backend (default gemini; or $SCREENER_AGENT)
--jd-dir DIR                job-description directory (default jd)
--resumes-dir DIR           resumes directory (default resumes)
--output-dir DIR            output directory (default output)
--output-file NAME          CSV filename (default shortlisted_candidates.csv)
--model NAME                model name (overrides GEMINI_MODEL / OLLAMA_MODEL)
--shortlist-threshold N     overall score >= N to shortlist (default 70)
--max-resumes N             process at most N resumes
--require-skill-grounding   require matched skills to appear in raw resume text
                            (blocks hallucinated/injected skills; may reduce synonym matching)
--version                   print version and exit
```

## Output
Results are saved to `output/shortlisted_candidates.csv`:
```csv
Candidate Name,Overall Score,Skill Match %,Experience Match %,Role Relevance %,Shortlisted (Yes/No),Feedback Notes
John Doe,92,100,100,85,Yes,"Solid candidate with relevant experience."
Jane Smith,65,33,100,85,No,"Good foundational skills, but less experience than required."
```
Scores are 0–100. `Shortlisted` = `Overall Score >= --shortlist-threshold`. Resumes that can't be read/parsed are skipped (and counted); a failed feedback/relevance call degrades gracefully rather than dropping the candidate.

## Generating sample resumes
```bash
python generate_resumes.py   # writes resumes/john_doe_resume.pdf and resumes/jane_smith_resume.pdf
```

## Tests
Offline test suite (no live LLM needed); requires `pytest`:
```bash
python -m pytest -q
```
Covers prompt-injection hardening, CSV-injection sanitization, robust LLM-output/JSON parsing, score clamping, null/type tolerance, defensive PDF handling, symlink containment, atomic output, secret scrubbing, skill matching/grounding, and an end-to-end `main()` run with a stub agent.
