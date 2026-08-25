import streamlit as st
from openai import OpenAI
import os

from dotenv import load_dotenv

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from utils import create_vector_db

from config import (
    MODEL_PATH,
     VECTOR_DB_PATH,
     TEMP_PDF_PATH
)

# =========================
# DeepSeek配置
# =========================

load_dotenv()


client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)



# =========================
# Embedding模型
# =========================


@st.cache_resource
def get_embeddings():

    embeddings = HuggingFaceEmbeddings(
        model_name=MODEL_PATH
    )

    return embeddings



# =========================
# 加载向量数据库
# =========================

def load_vector_db():

    embeddings = get_embeddings()

    db = FAISS.load_local(
        VECTOR_DB_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

    return db



# =========================
# 页面
# =========================

st.title("🎓 校园智能问答助手")



# =========================
# 初始化聊天记录
# =========================

if "messages" not in st.session_state:

    st.session_state.messages = []



# =========================
# 侧边栏功能
# =========================

with ((st.sidebar)):


    st.header("📚 知识库管理")



    uploaded_file = st.file_uploader(
        "上传PDF文件",
        type="pdf"
    )



    if uploaded_file:


        if st.button("生成知识库"):


            with st.spinner(
                "正在解析PDF并生成知识库..."
            ):
                with open(
                        TEMP_PDF_PATH,
                        "wb"

                ) as f:


                    f.write(
                        uploaded_file.getbuffer()
                    )



                count = create_vector_db(
                    "temp.pdf"
                )



                st.session_state.vector_ready = True



                st.success(
                    f"知识库生成完成，共 {count} 个文本块"
                )



    st.divider()



    st.header("聊天管理")


    if st.button("清空聊天记录"):


        st.session_state.messages = []

        st.rerun()




# =========================
# 显示历史聊天
# =========================


for message in st.session_state.messages:


    with st.chat_message(
        message["role"]
    ):

        st.write(
            message["content"]
        )




# =========================
# 用户输入
# =========================

question = st.chat_input(
    "请输入你的问题..."
)




if question:


    # 判断是否有知识库

    if "vector_ready" not in st.session_state:


        st.warning(
            "请先上传PDF并生成知识库"
        )

        st.stop()



    # 显示用户问题

    with st.chat_message(
        "user"
    ):

        st.write(question)



    # 保存用户消息

    st.session_state.messages.append(

        {
            "role": "user",
            "content": question
        }

    )



    # =========================
    # 加载知识库
    # =========================

    vector_db = load_vector_db()



    # =========================
    # 检索
    # =========================

    docs = vector_db.similarity_search_with_score(

        question,

        k=3

    )



    context = ""

    sources = []



    for doc, score in docs:


        context += doc.page_content + "\n\n"



        page = doc.metadata.get(
            "page",
            0
        )


        sources.append(

            {
                "page": page + 1,
                "content": doc.page_content
            }

        )




    # =========================
    # RAG提示词
    # =========================


    prompt = f"""

你是一个校园智能问答助手。

请严格根据下面提供的PDF内容回答。

要求：

1. 不允许编造信息。
2. 如果PDF没有相关内容，请明确告诉用户。
3. 回答简洁准确。


参考资料：

{context}


用户问题：

{question}

"""




    # =========================
    # 加入聊天历史
    # =========================


    messages = [

        {

            "role": "system",

            "content":
            "你是一个校园智能助手，回答必须依据提供的资料。"

        }

    ]



    messages.extend(
        st.session_state.messages
    )



    messages.append(

        {

            "role": "user",

            "content": prompt

        }

    )





    # =========================
    # 调用DeepSeek
    # =========================


    response = client.chat.completions.create(

        model="deepseek-chat",

        messages=messages

    )



    answer = response.choices[0].message.content





    # =========================
    # 显示回答
    # =========================


    with st.chat_message(
        "assistant"
    ):


        st.write(answer)



        st.divider()



        st.write(
            "📚 参考原文："
        )



        for source in sources:


            with st.expander(

                f"查看第 {source['page']} 页"

            ):

                st.write(
                    source["content"]
                )





    # 保存AI回答


    st.session_state.messages.append(

        {

            "role": "assistant",

            "content": answer

        }

    )