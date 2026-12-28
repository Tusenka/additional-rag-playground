import os
from dotenv import load_dotenv
from unstructured.partition.pdf import partition_pdf
from langchain_core.documents import Document
from unstructured_client.models import shared
from unstructured.documents.elements import CompositeElement, Table
from unstructured_client.models.errors import SDKError
from unstructured.staging.base import dict_to_elements
from pdfminer.high_level import extract_text
from langchain.chat_models import ChatOpenAI
from unstructured_client import UnstructuredClient
from langchain.prompts import PromptTemplate
from langchain.schema.messages import HumanMessage
from langchain.prompts.chat import (
    HumanMessagePromptTemplate,
    SystemMessagePromptTemplate,
)
from colorama import Fore
from PIL import Image
import base64
import io

load_dotenv()
# from unstructured.staging.base import elements_to_json
filepaths = ["./docs/text-splitters.pdf", "./docs/rag.pdf"]
pdf_elements = []
documents = []
directory = "./figures/"
UNSTRUCTURED_API_KEY = os.environ.get("UNSTRUCTURED_API_KEY")
model = ChatOpenAI()
gpt4 = ChatOpenAI(model="gpt-4-turbo", max_tokens=1024)

client = UnstructuredClient(
    api_key_auth=UNSTRUCTURED_API_KEY,
)


def element_to_document(element):
    if isinstance(element, CompositeElement):
        content = element.text  # Assuming CompositeElement has a text attribute
    elif isinstance(element, Table):
        content = str(element.to_dict())  # Assuming Table has a to_list method to convert to a list
    else:
        content = str(element)  # Fallback to string representation for unknown types
    return Document(page_content=content)


# Extracts the elements from the PDF
def extract_elements_from_pdf(filepaths):
    """ extract elements from pdf with partition_pdf"""
    pass



def process_pdf_documents():
    """Process the PDF documents and extract elements."""    
    pass

