from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate

# Load .env variables (GROQ_API_KEY)
load_dotenv()

# ✅ Pick a currently supported Groq model
# Change ONLY this if Groq updates models
GROQ_MODEL = "llama-3.1-8b-instant"

llm = ChatGroq(
    model=GROQ_MODEL,
    temperature=0
)


def analyze_resume(full_resume: str, job_description: str) -> str:
    """
    Analyze a resume against a job description and return structured feedback.
    """

    template = """
You are an AI assistant specialized in resume analysis and recruitment.

Analyze the given resume and compare it with the job description.

### RESPONSE FORMAT (STRICT)

**OVERVIEW**
- Match Percentage:
- Matched Skills:
- Unmatched Skills:

**DETAILED ANALYSIS**
1. Overall match percentage with reasoning
2. Skills from the job description found in the resume
3. Skills missing from the resume

**ADDITIONAL COMMENTS**
- Suggestions for the recruiter or HR manager

Resume:
{resume}

Job Description:
{job_description}

Analysis:
"""

    prompt = PromptTemplate(
        input_variables=["resume", "job_description"],
        template=template
    )

    chain = prompt | llm

    response = chain.invoke(
        {
            "resume": full_resume,
            "job_description": job_description
        }
    )

    return response.content
