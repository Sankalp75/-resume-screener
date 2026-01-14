import os
import csv
import PyPDF2
import google.genai as genai
import json
import argparse
from dotenv import load_dotenv
import ollama

# Load environment variables from .env file
load_dotenv()

def get_ollama_agent():
    """
    Returns an Ollama agent.
    """
    host = os.environ.get("OLLAMA_HOST")
    if not host:
        raise ValueError("OLLAMA_HOST environment variable not set.")
    
    return ollama.Client(host=host)


def get_ai_agent(agent_name, gemini_models=None):
    """
    Factory function to get the specified AI agent.
    """
    if agent_name == "gemini":
        if not gemini_models:
            raise ValueError("Gemini models object not provided to get_ai_agent.")
        return gemini_models
    elif agent_name == "ollama":
        return get_ollama_agent()
    else:
        raise ValueError(f"Unknown agent: {agent_name}")

def parse_jd(agent, agent_name, jd_text):
    """
    Parses the job description to extract key information.
    """
    prompt = f"""
    Analyze the following job description and extract the key information in JSON format.
    The JSON object should have the following keys:
    - "required_skills": A list of must-have skills.
    - "optional_skills": A list of nice-to-have skills.
    - "minimum_experience": The minimum years of experience required.
    - "role_seniority": The seniority of the role (e.g., Junior, Senior, Lead).
    - "domain_keywords": A list of domain-specific keywords.

    Job Description:
    {jd_text}
    """
    if agent_name == "gemini":
        response = agent.generate_content(model="gemini-3-flash-preview", contents=prompt)
        cleaned_response = response.text.strip().replace('`', '').replace('json', '')
    else: # Ollama
        response = agent.chat(
            model="qwen3-vl:2b",
            messages=[{"role": "user", "content": prompt}]
        )
        cleaned_response = response['message']['content'].strip().replace('`', '').replace('json', '')

    try:
        return json.loads(cleaned_response)
    except json.JSONDecodeError:
        print("Error: Failed to decode JSON from the JD parsing response.")
        return None

def parse_resume(agent, agent_name, resume_text):
    """
    Parses a resume to extract key information.
    """
    prompt = f"""
    Analyze the following resume and extract the key information in JSON format.
    The JSON object should have the following keys:
    - "name": The candidate's full name.
    - "skills": A list of the candidate's skills.
    - "experience_years": The total years of relevant experience.
    - "education": A list of the candidate's educational qualifications.
    - "past_roles": A list of the candidate's past job titles.
    - "keywords": A list of keywords found in the resume.

    Resume:
    {resume_text}
    """
    if agent_name == "gemini":
        response = agent.generate_content(model="gemini-3-flash-preview", contents=prompt)
        cleaned_response = response.text.strip().replace('`', '').replace('json', '')
    else: # Ollama
        response = agent.chat(
            model="qwen3-vl:2b",
            messages=[{"role": "user", "content": prompt}]
        )
        cleaned_response = response['message']['content'].strip().replace('`', '').replace('json', '')

    try:
        return json.loads(cleaned_response)
    except json.JSONDecodeError:
        print("Error: Failed to decode JSON from the resume parsing response.")
        return None

def calculate_scores(agent, agent_name, jd_profile, resume_profile):
    """
    Calculates the scores for a resume based on the job description.
    """
    if not jd_profile or not resume_profile:
        return {
            "skill_match": 0,
            "experience_match": 0,
            "role_relevance": 0,
            "overall_score": 0
        }

    # Skill Match Score
    required_skills = jd_profile.get("required_skills", [])
    candidate_skills = resume_profile.get("skills", [])
    matched_required_skills = [s for s in required_skills if s.lower() in [cs.lower() for cs in candidate_skills]]
    skill_match_score = (len(matched_required_skills) / len(required_skills)) * 100 if required_skills else 0

    # Experience Match Score
    try:
        required_experience = int(jd_profile.get("minimum_experience", 0))
    except ValueError:
        required_experience = 0
    
    try:
        candidate_experience = int(resume_profile.get("experience_years", 0))
    except ValueError:
        candidate_experience = 0

    experience_match_score = min((candidate_experience / required_experience) * 100, 100) if required_experience > 0 else 100

    # Role Relevance Score
    prompt = f"""
    Based on the following job description and resume, rate the relevance of the candidate's past roles and keywords on a scale of 0 to 100.
    Return only the number.

    Job Description:
    - Role Seniority: {jd_profile.get("role_seniority", "N/A")}
    - Domain Keywords: {', '.join(jd_profile.get("domain_keywords", []))}

    Resume:
    - Past Roles: {', '.join(resume_profile.get("past_roles", []))}
    - Keywords: {', '.join(resume_profile.get("keywords", []))}
    """
    if agent_name == "gemini":
        response = agent.generate_content(model="gemini-3-flash-preview", contents=prompt)
        role_relevance_score = int(response.text.strip())
    else: # Ollama
        response = agent.chat(
            model="qwen3-vl:2b",
            messages=[{"role": "user", "content": prompt}]
        )
        role_relevance_score = int(response['message']['content'].strip())


    # Extras score for optional skills
    optional_skills = jd_profile.get("optional_skills", [])
    matched_optional_skills = [s for s in optional_skills if s.lower() in [cs.lower() for cs in candidate_skills]]
    extras_score = (len(matched_optional_skills) / len(optional_skills)) * 100 if optional_skills else 0

    # Overall Score
    overall_score = (skill_match_score * 0.4) + \
                    (experience_match_score * 0.3) + \
                    (role_relevance_score * 0.2) + \
                    (extras_score * 0.1)

    return {
        "skill_match": round(skill_match_score),
        "experience_match": round(experience_match_score),
        "role_relevance": round(role_relevance_score),
        "overall_score": round(overall_score)
    }

def generate_feedback(agent, agent_name, scores):
    """
    Generates feedback for a candidate based on their scores.
    """
    prompt = f"""
    Based on the following scores, provide a brief, neutral, and professional feedback for the candidate.
    The feedback should highlight strengths and areas for improvement.

    Scores:
    - Skill Match: {scores.get("skill_match", 0)}%
    - Experience Match: {scores.get("experience_match", 0)}%
    - Role Relevance: {scores.get("role_relevance", 0)}%
    """
    if agent_name == "gemini":
        response = agent.generate_content(model="gemini-3-flash-preview", contents=prompt)
        return response.text.strip()
    else: # Ollama
        response = agent.chat(
            model="qwen3-vl:2b",
            messages=[{"role": "user", "content": prompt}]
        )
        return response['message']['content'].strip()


def main():
    """
    Main function to run the resume screening tool.
    """
    parser = argparse.ArgumentParser(description="Resume Screening Tool")
    parser.add_argument("--agent", type=str, default="gemini", choices=["gemini", "ollama"],
                        help="The AI agent to use for processing.")
    args = parser.parse_args()

    # Initialize Gemini models once if the Gemini agent is selected
    gemini_models = None
    if args.agent == "gemini":
        api_key = os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            print("Error: GOOGLE_API_KEY environment variable not set for Gemini agent.")
            return
        # Ensure the API key is passed to genai.Client()
        genai_client = genai.Client(api_key=api_key)
        gemini_models = genai_client.models
    
    try:
        agent = get_ai_agent(args.agent, gemini_models=gemini_models)
    except ValueError as e:
        print(f"Error: {e}")
        return

    jd_dir = "jd"
    resumes_dir = "resumes"
    output_dir = "output"

    # Find the JD file
    jd_file = None
    if not os.path.exists(jd_dir):
        print(f"Error: Directory '{jd_dir}' not found.")
        return
    for filename in os.listdir(jd_dir):
        if filename.endswith(".txt") or filename.endswith(".pdf"):
            jd_file = os.path.join(jd_dir, filename)
            break
    
    if not jd_file:
        print(f"Error: No job description file found in the '{jd_dir}' directory.")
        return

    print(f"Using {args.agent} agent.")
    print("Parsing job description...")
    # Read the JD text
    if jd_file.endswith(".pdf"):
        with open(jd_file, "rb") as f:
            pdf_reader = PyPDF2.PdfReader(f)
            jd_text = ""
            for page in pdf_reader.pages:
                jd_text += page.extract_text()
    else:
        with open(jd_file, "r") as f:
            jd_text = f.read()

    # Parse the JD
    jd_profile = parse_jd(agent, args.agent, jd_text)
    if not jd_profile:
        print("Error: Failed to parse the job description. Exiting.")
        return
    print("Job description parsed successfully.")

    # Process each resume
    results = []
    if not os.path.exists(resumes_dir):
        print(f"Error: Directory '{resumes_dir}' not found.")
        return

    resume_files = [f for f in os.listdir(resumes_dir) if f.endswith(".pdf")]
    if not resume_files:
        print(f"No PDF resumes found in the '{resumes_dir}' directory.")
        return

    for filename in resume_files:
        print(f"Processing resume: {filename}...")
        resume_file = os.path.join(resumes_dir, filename)
        
        try:
            with open(resume_file, "rb") as f:
                pdf_reader = PyPDF2.PdfReader(f)
                resume_text = ""
                for page in pdf_reader.pages:
                    resume_text += page.extract_text()

            # Parse the resume
            resume_profile = parse_resume(agent, args.agent, resume_text)
            if not resume_profile:
                print(f"Warning: Could not parse resume {filename}. Skipping.")
                continue

            # Calculate scores
            scores = calculate_scores(agent, args.agent, jd_profile, resume_profile)

            # Generate feedback
            feedback = generate_feedback(agent, args.agent, scores)

            # Append results
            results.append({
                "Candidate Name": resume_profile.get("name", "N/A"),
                "Overall Score": scores.get("overall_score", 0),
                "Skill Match %": scores.get("skill_match", 0),
                "Experience Match %": scores.get("experience_match", 0),
                "Role Relevance %": scores.get("role_relevance", 0),
                "Shortlisted (Yes/No)": "Yes" if scores.get("overall_score", 0) >= 70 else "No",
                "Feedback Notes": feedback
            })
            print(f"Finished processing {filename}.")
        except Exception as e:
            print(f"An error occurred while processing {filename}: {e}")


    # Generate CSV output
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    output_file = os.path.join(output_dir, "shortlisted_candidates.csv")
    
    if not results:
        print("No resumes were processed successfully. No output file generated.")
        return

    print("Generating CSV output...")
    with open(output_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "Candidate Name", "Overall Score", "Skill Match %", 
            "Experience Match %", "Role Relevance %", 
            "Shortlisted (Yes/No)", "Feedback Notes"
        ])
        writer.writeheader()
        writer.writerows(results)

    print(f"Successfully generated the shortlist at {output_file}")

if __name__ == "__main__":
    main()
