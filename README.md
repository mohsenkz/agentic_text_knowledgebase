# agentic_text_knowledgebase
Agentic Construction of Scientific Corpora for Training Language Models


## Components

1. Main Controller	
(Overall Orchestration)	Runs the main loop, manages the article queue, calls other modules in sequence, and checks the "Stop?" conditions.	(Core Python)
2. API & Article Fetcher	
Use Academic APIs, Download PDF	Interacts with APIs like Semantic Scholar/PubMed to get metadata. Downloads PDF files from URLs.	requests, pymed, semanticscholar
3. Text Extractor	
Convert PDF to text	Parses PDF files and extracts raw text content. Handles potential errors from malformed PDFs.	PyMuPDF (fitz), pdfplumber
4. Text Processor	
Refine text, Extract references	Cleans raw text, performs chunking and boilerplate removal, and extracts citation strings using pattern matching.	re (for regex), nltk, spacy
5. Score Calculator	
Scoring & Prioritization Queue	Calculates the weighted score from metadata (citations, recency). Calls an LLM for relevance scoring.	(Core Python)
6. LLM Client	
Two-pass LLM scoring	Sends text (abstracts or full text) to a large language model and gets back a relevance score.	google-generativeai, openai
7. Embedding Generator	
Use pre-trained model	
Takes refined text chunks and uses a model (like BioBERT) to convert them into vector embeddings.	transformers, sentence-transformers
8. Vector Database Client	
Save embeddings to Vector DB	Manages the connection to your vector database. Handles storing, deduplicating (with DOIs), and searching for articles.	chromadb, faiss-cpu, pinecone-client
9. Review Interface	
Human-in-the-loop validation	Presents high-priority articles to a human expert for a quick "go/no-go" decision before full processing.	streamlit, Flask, or just input()


## Required Packages

pip3.11 install semanticscholar requests tqdm openai pandas openpyxl dacite
pip3.11 install google-generativeai PyMuPDF sentence-transformers torch chromadb semanticscholar
