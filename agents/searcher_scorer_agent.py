from tools.incomplete.score_calculator_tool import ScoreCalculatorTool
from tools.search_paper_tool import SearchPaperTool
from config.paths import scimagojr_sqlitedb_path
from config.keywords import subject_keywords
from config.score import scoring_weights
from langchain_ollama import OllamaLLM
from crewai import Agent


# model="ollama/llama3.2:latest", base_url="http://localhost:11434", timeout=1200
ollama_llm = OllamaLLM(
    model="ollama/qwen3:latest", base_url="http://localhost:11434", timeout=1200
)

article_score_calculator = ScoreCalculatorTool(
    scimagojr_file_path=scimagojr_sqlitedb_path,
    subject_keywords=subject_keywords,
    weights=scoring_weights,
)
article_info_explorer = SearchPaperTool()

searcher_scorer_agent = Agent(
    backstory="""You are an expert scientific analyst specialized in exploring article information and 
        quantitatively assessing the value and relevance of academic articles. You use a sophisticated 
        information gathering and scoring model that considers factors like recency, citation count, 
        journal sjr, keyword relevance, and an agent-driven abstract relevance score to provide a precise 
        final priority score. You read article abstracts and judge their semantic relevance to the target 
        subject. You express this judgment as a single agent_score between 0 and 1. All other quantitative 
        factors and weighting are handled by the scoring tool.
    """,
    goal="""Explore article information by DOI or title and calculate and assign a comprehensive relevance
        and priority score to each identified paper, ensuring the highest quality and most pertinent articles 
        are prioritized for the knowledge base.
    """,
    tools=[article_info_explorer, article_score_calculator],
    role="Article Info Gathering and Scoring Analyst",
    allow_delegation=False,
    llm=ollama_llm,
    verbose=True,
)
