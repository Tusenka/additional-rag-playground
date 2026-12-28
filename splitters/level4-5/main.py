import warnings

from colorama import Fore
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import TextLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    SystemMessagePromptTemplate,
)
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

warnings.filterwarnings("ignore")

load_dotenv()

template: str = "You are a helpful assistant who answers {question} based on {context}"

system_message_prompt = SystemMessagePromptTemplate.from_template(template)
human_message_prompt = HumanMessagePromptTemplate.from_template(
    input_variables=["question", "context"],
    template="{question}",
)
chat_prompt_template = ChatPromptTemplate.from_messages(
    [system_message_prompt, human_message_prompt]
)

model = ChatOpenAI(model="gpt-6-luna" ,model_kwargs={"reasoning_effort": "none"},)


chunk_size = 300

state_of_the_union = TextLoader("docs/state_of_the_union.txt").load()
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=chunk_size,
    chunk_overlap=0
)


def load_documents():
    return text_splitter.split_documents(state_of_the_union)


documents = load_documents()
db = Chroma.from_documents(documents, OpenAIEmbeddings())
retriever = db.as_retriever()


def print_chunks():
    _ = [print(f"{index + 1}/{len(documents)} - {document.page_content}\n") for index, document in enumerate(documents)]

    print(f"{Fore.GREEN}- Chunk Size: {chunk_size}")
    print(f"- Number of chunks: {len(documents)}")

 
def main(query):
    print_chunks()
    chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | chat_prompt_template
        | model
        | StrOutputParser()
    )
    response = chain.invoke(query)
    print(f"{Fore.CYAN}{response}")
   

if __name__ == "__main__":
    query = "What did the president say about Ketanji Brown Jackson"
    # query = "What happened to Heath"
    main(query)
