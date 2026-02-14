from tools.find_pdf_urls_tool import FindPdfLinksToolInput
from tools.human_approve_tool import HumanApprovePdfTool
from tools.download_pdf_tool import DownloadPdfTool
from langchain_ollama import OllamaLLM
from crewai import Agent

ollama_llm = OllamaLLM(
    model="ollama/llama3.2:latest", base_url="http://localhost:11434", timeout=1200
)

human_approve_tool = HumanApprovePdfTool()
urls_finder_tool = FindPdfLinksToolInput()
download_pdf_tool = DownloadPdfTool()

pdf_downloader_agent = Agent(
    goal="""For a given query (DOI or title), firstly find all available urls to PDF file. Then call download
        tool to get the PDF file by the urls. If no urls provided or the article is not open access, call human 
        approve tool to download manually or exclude the article.
    """,
    backstory="""You are a web crawler and downlader bot. You must crawl the websites and get urls to download 
        the article PDF. For a given query (DOI or title), you first find all available paid and open access urls
        to the PDF file. Then call download tool to get the PDF file by the urls. If no urls provided or the 
        article is not open access, call human approve tool to download manually or exclude the article.
    """,
    tools=[urls_finder_tool, download_pdf_tool, human_approve_tool],
    role="Download pdf file for given article",
    allow_delegation=False,
    llm=ollama_llm,
    verbose=True,
)
