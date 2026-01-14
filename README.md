# AI-Powered Resume Screener

## Project Description
This project is an AI-powered resume screening tool designed to automate and streamline the initial candidate evaluation process. It leverages Large Language Models (LLMs) to parse job descriptions and resumes, calculate compatibility scores, and generate tailored feedback for applicants. This helps recruiters and hiring managers efficiently identify the most suitable candidates for a given role.

## Features
-   **Job Description Parsing**: Extracts key requirements, skills, and experience from job descriptions.
-   **Resume Parsing**: Extracts candidate information such as skills, experience, education, and past roles from PDF resumes.
-   **Compatibility Scoring**: Calculates scores for skill match, experience match, and role relevance between a candidate's resume and a job description.
-   **AI Feedback Generation**: Provides concise, professional feedback for candidates, highlighting strengths and areas for improvement.
-   **CSV Output**: Generates a CSV report with screening results, including overall scores and shortlisting status.
-   **Flexible AI Backend**: Supports both Google Gemini and Ollama (local LLM) as AI agents.

## Technologies Used
-   Python 3
-   Google Gemini API (for LLM processing)
-   Ollama (for local LLM processing, e.g., Qwen)
-   PyPDF2 (for PDF parsing)
-   python-dotenv (for environment variable management)
-   fpdf2 (for generating sample PDF resumes)
-   Git for version control

## Setup and Installation

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/resume-screener.git
cd resume-screener
```
*(Note: If you are already in the project directory, you can skip `git clone` and `cd`.)*

### 2. Install Dependencies
Ensure you have Python 3 installed. Then, install the required Python libraries:
```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Create a file named `.env` in the project root directory and add your AI agent configurations:

#### For Google Gemini:
```dotenv
GOOGLE_API_KEY="your_gemini_api_key_here"
```

#### For Ollama (Local LLM):
Ensure Ollama is installed, running, and you have downloaded the `qwen3-vl:2b` model (or similar compatible model used in `screener.py`).
```bash
ollama run qwen3-vl:2b
```
Then, add the host to your `.env` file:
```dotenv
OLLAMA_HOST="http://localhost:11434" # Or your Ollama host
```
*(Replace placeholders with your actual API key and Ollama host.)*

## Usage

1.  **Place Job Description**: Put your job description text file (e.g., `job_description.txt`) or PDF in the `jd/` directory.
2.  **Place Resumes**: Place candidate resumes (PDF format) in the `resumes/` directory.
    *(Sample resumes can be generated using `python generate_resumes.py`)*
3.  **Run the Screener**: Execute the `screener.py` script, specifying your preferred AI agent:

    #### Using Google Gemini:
    ```bash
    python screener.py --agent gemini
    ```

    #### Using Ollama:
    ```bash
    python screener.py --agent ollama
    ```

## Output
The screening results will be saved in a CSV file named `shortlisted_candidates.csv` in the `output/` directory. This file will contain candidate names, various score percentages, shortlisting status, and AI-generated feedback.

## Example Output (shortlisted_candidates.csv)
```csv
Candidate Name,Overall Score,Skill Match %,Experience Match %,Role Relevance %,Shortlisted (Yes/No),Feedback Notes
John Doe,85,90,80,85,Yes,"Strong match on skills and experience, highly relevant past roles."
Jane Smith,65,70,60,65,No,"Good foundational skills, but less experience than required and roles not perfectly aligned."
```