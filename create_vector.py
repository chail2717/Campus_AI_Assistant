import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


# =========================
# 1. 加载学生手册PDF
# =========================

pdf_path = "knowledge_base/student_handbook.pdf"

print("正在读取学生手册...")

loader = PyPDFLoader(pdf_path)

documents = loader.load()

print(f"PDF页数: {len(documents)}")


# =========================
# 2. 文本切分
# =========================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

texts = text_splitter.split_documents(documents)

print(f"切分后的文本数量: {len(texts)}")


# =========================
# 3. 创建Embedding模型
# =========================

print("正在加载中文向量模型...")

embeddings = HuggingFaceEmbeddings(
    model_name=r"C:\Users\30525\.cache\modelscope\models\AI-ModelScope--bge-small-zh-v1.5\snapshots\master"
)


# =========================
# 4. 创建FAISS向量数据库
# =========================

print("正在生成向量数据库...")

vector_db = FAISS.from_documents(
    texts,
    embeddings
)


# =========================
# 5. 保存向量数据库
# =========================

save_path = "vector_db"

vector_db.save_local(save_path)


print("====================")
print("向量数据库创建完成！")
print(f"保存位置: {save_path}")
print("====================")