"""Generate sample PDF resumes for testing the screener."""

import os

from fpdf import FPDF
from fpdf.enums import Align, XPos, YPos

# Resume 1 Content
resume1_content = """
John Doe
(123) 456-7890 | john.doe@email.com | linkedin.com/in/johndoe | github.com/johndoe

Summary
Experienced software engineer with a proven track record of delivering high-quality solutions in fast-paced environments. Proficient in Python, Java, and C++, with a strong foundation in full-stack web development.

Experience
Software Engineer | Tech Solutions Inc. | New York, NY | 2020 - Present
- Developed and maintained scalable backend services using Python and Django.
- Implemented new features for a customer-facing web application using React and Node.js.
- Optimized database queries and schema designs (PostgreSQL), improving data retrieval efficiency by 25%.

Education
Bachelor of Science in Computer Science | University of Technology | 2016 - 2020

Skills
- Programming Languages: Python, Java, C++, JavaScript
- Frameworks & Libraries: Django, React, Node.js
- Databases: PostgreSQL, MySQL, MongoDB
- Cloud Platforms: AWS
"""

# Resume 2 Content
resume2_content = """
Jane Smith
(987) 654-3210 | jane.smith@email.com | linkedin.com/in/janesmith | github.com/janesmith

Summary
Highly motivated and results-oriented software engineer with 5 years of experience in building and maintaining web applications. Expertise in JavaScript, Python, and cloud technologies.

Experience
Senior Software Engineer | Innovate Corp. | San Francisco, CA | 2021 - Present
- Led the development of a new e-commerce platform, focusing on front-end components with React and TypeScript.
- Mentored junior developers and conducted code reviews to ensure code quality.
- Worked with AWS services like EC2, S3, and Lambda.

Software Developer | Another Company | Remote | 2019 - 2021
- Contributed to the development of a mobile application using React Native.
- Assisted in debugging and resolving software defects.

Education
Master of Science in Software Engineering | State University | 2017 - 2019
Bachelor of Science in Computer Science | City College | 2013 - 2017

Skills
- Programming Languages: JavaScript, Python, Go
- Frameworks & Libraries: React, TypeScript, Node.js, Express.js
- Databases: MongoDB, Redis
- Cloud Platforms: AWS, GCP
- Tools & Technologies: Docker, Kubernetes, Git, Jenkins
"""


def create_pdf(filename, content):
    """Write `content` to a PDF, wrapping long lines and creating output dirs."""
    directory = os.path.dirname(filename)
    if directory:
        os.makedirs(directory, exist_ok=True)

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("helvetica", size=12)
    pdf.set_margins(15, 15, 15)

    for line in content.split("\n"):
        if line.strip() == "":
            pdf.ln(4)  # blank line between sections
            continue
        pdf.multi_cell(
            0, 6, text=line,
            align=Align.L,
            new_x=XPos.LMARGIN, new_y=YPos.NEXT,
        )

    pdf.output(filename)


if __name__ == "__main__":
    create_pdf("resumes/john_doe_resume.pdf", resume1_content)
    create_pdf("resumes/jane_smith_resume.pdf", resume2_content)
    print("Successfully created resume PDFs.")
