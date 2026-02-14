from tools.incomplete.citations_collect_tool import CitationsCollectTool
from tools.normalized_metedata_tool import NormalizeMetadataTool
from tools.incomplete.reference_extract_tool import ReferenceExtractTool
from langchain_ollama import OllamaLLM
from crewai import Agent


ollama_llm = OllamaLLM(
    model="ollama/qwen3:latest", base_url="http://localhost:11434", timeout=1200
)

references_tool = ReferenceExtractTool()
normalize_tool = NormalizeMetadataTool()
citations_tool = CitationsCollectTool()

citation_ref_collector_agent = Agent(
    backstory="""You are an expert scientific analyst specialized in exploring article information and 
        quantitatively assessing the value and relevance of academic articles. You use a sophisticated 
        information gathering and scoring model that considers factors like recency, citation count, 
        journal sjr, keyword relevance, and an LLM-driven abstract relevance score to provide a precise 
        final priority score. You read article abstracts and judge their semantic relevance to the target 
        subject. You express this judgment as a single agent_score between 0 and 1. All other quantitative 
        factors and weighting are handled by the scoring tool.
    """,
    goal="""Explore article information by DOI or title and calculate and assign a comprehensive relevance
        and priority score to each identified paper, ensuring the highest quality and most pertinent articles 
        are prioritized for the knowledge base.
    """,
    tools=[references_tool, normalize_tool, citations_tool],
    role="Research Article Scoring Analyst",
    allow_delegation=False,
    llm=ollama_llm,
    verbose=True,
)
