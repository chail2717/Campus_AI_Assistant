import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from config import MODEL_PATH, VECTOR_DB_PATH





def get_embeddings():

    return HuggingFaceEmbeddings(
        model_name=MODEL_PATH
    )




def create_vector_db(pdf_path):


    # 读取PDF

    loader = PyPDFLoader(pdf_path)

    documents = loader.load()



    # 文本切分

    splitter = RecursiveCharacterTextSplitter(

        chunk_size=500,

        chunk_overlap=50

    )


    texts = splitter.split_documents(
        documents
    )



    # 向量模型

    embeddings = get_embeddings()



    # 创建数据库

    db = FAISS.from_documents(

        texts,

        embeddings

    )



    # 保存

    if os.path.exists("vector_db"):

        import shutil

        shutil.rmtree(
            "vector_db"
        )

    db.save_local(
        VECTOR_DB_PATH
    )


    return len(texts)