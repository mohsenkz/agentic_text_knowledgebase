from tools.reference_extractore_tool import ReferenceExtractorTool
from tools.get_paper_details_tool import GetPaperDetailsTool
from langchain_ollama import OllamaLLM
from crewai import Agent

ollama_llm = OllamaLLM(
    model="ollama/llama3.2:latest", base_url="http://localhost:11434", timeout=1200
)
reference_extractor_tool = ReferenceExtractorTool()
get_paper_details_tool = GetPaperDetailsTool()

text_extractor_agent = Agent(
    goal="""Convert PDF files to text chuncs, extract usefull structured data from PDF file.
        You also separate references chunck to be analysed and extract references by next agent.
    """,
    backstory="""You are an accurate text converter, You convert all pages to a text chunk and 
        extract usefull structured information to use in pertraining LLMs. You also provide raw
        references chunk to the next agent.
    """,
    tools=[get_paper_details_tool, reference_extractor_tool],
    role="Pdf to text converter",
    allow_delegation=False,
    llm=ollama_llm,
    verbose=True,
)
