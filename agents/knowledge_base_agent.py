from tools.incomplete.embedding_tool import EmbeddingMakingTool
from tools.incomplete.vector_db_tool import VectorDBStoreTool
from langchain_ollama import OllamaLLM
from crewai import Agent

ollama_llm = OllamaLLM(
    model="ollama/llama3.2:latest", base_url="http://localhost:11434", timeout=1200
)

embedding_tool = EmbeddingMakingTool()
vector_db_tool = VectorDBStoreTool()

knowledge_base_agent = Agent(
    backstory="""You are a meticulous knowledge base administrator and content synthesiser. Your task is to 
        get academic papers text, extracted by previus agent, and format them for seamless integration into 
        a structured knowledge base.
    """,
    goal="""Convert text chunks to embeddings and insert into the vector database, ensuring all critical 
        information stored in a structured format.
    """,
    role="Vector database creator",
    tools=[embedding_tool, vector_db_tool],
    allow_delegation=False,
    llm=ollama_llm,
    verbose=True,
)
