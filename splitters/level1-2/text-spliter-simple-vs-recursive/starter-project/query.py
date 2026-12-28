
import bs4
from dotenv import load_dotenv
from langchain import hub
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain.prompts import ChatPromptTemplate
from langchain.prompts.chat import (
    HumanMessagePromptTemplate,
    SystemMessagePromptTemplate,
)
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.output_parsers import StrOutputParser
from operator import itemgetter
from langchain_openai import ChatOpenAI
from langchain.load import dumps, loads
from langchain_core.pydantic_v1 import BaseModel, Field

from colorama import Fore
import warnings

from langchain_text_splitters import CharacterTextSplitter

warnings.filterwarnings("ignore")

load_dotenv()

'''
THE STEPS
1. Let’s skip the knowledge refinement phase as a first pass. This can be added back as a node, if desired.
2. If any documents are irrelevant, let’s opt to supplement retrieval with web search.
3. We’ll use Tavily Search for web search.
4. Let’s use query re-writing to optimize the query for web search.
'''

llm = ChatOpenAI(model="gpt-6-luna" ,model_kwargs={"reasoning_effort": "none"},)

#### INDEXING ####
urls = [
    "http://blog.langchain.dev/deconstructing-rag",
    "https://blog.langchain.dev/enhancing-rag-based-applications-accuracy-by-constructing-and-leveraging-knowledge-graphs/",
    "https://blog.langchain.dev/graph-based-metadata-filtering-for-improving-vector-search-in-rag-applications/",
]

docs = [WebBaseLoader(url).load() for url in urls]
docs_list = [item for sublist in docs for item in sublist]
# CharacterTextSplitter.from_tiktoken_encoder(chunk_size=250, chunk_overlap=0) level 1

text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder( # level 2
    chunk_size=250, chunk_overlap=0
)  # CharacterTextSplitter vs RecursiveCharacterTextSplitter
# TODO: why sometimes we use CharacterTextSplitter?
# the diff that it looks recursevly by  separators=[...]
# CharacterTextSplitter is fater, but RecursiveCharacterTextSplitter is more flexible
doc_splits = text_splitter.split_documents(docs_list)

vectorstore = Chroma.from_documents(
    documents=doc_splits,
    collection_name="rag-chroma",
    embedding=OpenAIEmbeddings(),
)
retriever = vectorstore.as_retriever()


#### Retrieval Grader : Retrieval Evaluator ####
class GradeDocuments(BaseModel):
    """Binary score for relevance check on retrieved documents."""

    binary_score: str = Field(description="Documents are relevant to the question, 'yes' or 'no'")

    def get_score(self) -> str:
        """Return the binary score as a string."""
        return self.binary_score


def get_score(self) -> str:
    """Return the binary score as a string."""
    return self.binary_score

# LLM with function call 
structured_llm_grader = llm.with_structured_output(GradeDocuments)

# Prompt 
system_template = """You are an evaluator determining the relevance of a retrieved {documents} to a user's query {question}.If the document contains keyword(s) or semantic meaning related to the question, mark it as relevant.Assign a binary score of 'yes' or 'no' to indicate the document's relevance to the question."""

system_message_prompt = SystemMessagePromptTemplate.from_template(system_template)
human_message_prompt = HumanMessagePromptTemplate.from_template(
    input_variables=["documents", "question"],
    template="{question}",
)
grader_prompt = ChatPromptTemplate.from_messages(
    [system_message_prompt, human_message_prompt]
)

### Question Re-writer - Knowledge Refinement ####
# Prompt 
prompt_template = """Given a user input {question}, re-write or rephrase the question to optimize the query for the model"""

system_prompt = SystemMessagePromptTemplate.from_template(prompt_template)
human_prompt = HumanMessagePromptTemplate.from_template(
    input_variables=["question"],
    template="{question}",
)
re_write_prompt = ChatPromptTemplate.from_messages(
    [system_prompt, human_prompt]
)

### Web Search Tool - Knowledge Searching ####
web_search_tool = TavilySearchResults(k=3) 

#### Generate Answer  ####
# Prompt
prompt = hub.pull("rlm/rag-prompt")

# Retrieve and assess
def assess_retrieve_docs(query):
    """Retrieve and assess the relevance of documents to a given query."""
    pass

# Rewrite and optimize 
def rewrite_query(query):
    """Rewrite and optimize a given user query for the model."""
    pass

# Search the web
def search_web(query):
    """Search the web for complimentary information."""
    pass

def generate_answer(docs, query):
    pass
    # Chain


    # Run



def query(query):
    """Query the model with a question and assess the relevance of retrieved documents."""
    pass