from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


## Loads and splits the pdf document into chunks

def load_split_pdf(file_path):
    loader = PyPDFLoader(file_path)
    documents = loader.load()


    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size = 100,
        chunk_overlap = 20,
        separators = ["\n\n","\n"," ",""]
    )


    #splits loaded documents into chunks
    chunks = text_splitter.split_documents(documents)
    return documents,chunks