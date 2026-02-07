from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

embeddings = HuggingFaceEmbeddings(model_name = "sentence-transformers/all-mpnet-base-v2")

def create_vector_store(chunks):

    vector_store = FAISS.from_documents(
        documents = chunks,
        embedding = embeddings
    )

    return vector_store



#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