import os


# =====================
# 项目路径
# =====================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)



# =====================
# Embedding模型路径
# =====================

MODEL_PATH = os.getenv(
    "MODEL_PATH",
    "BAAI/bge-small-zh-v1.5"
)



# =====================
# 向量数据库路径
# =====================

VECTOR_DB_PATH = os.path.join(
    BASE_DIR,
    "vector_db"
)



# =====================
# 临时文件路径
# =====================

TEMP_PDF_PATH = os.path.join(
    BASE_DIR,
    "temp.pdf"
)