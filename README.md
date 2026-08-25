
<img width="2046" height="1188" alt="3ff183479548ac5169cf7f0d9d9fc131" src="https://github.com/user-attachments/assets/8607933c-c2fd-4836-aa3d-6da41f69c713" />



# 🎓 校园智能问答助手

基于大语言模型和RAG技术的校园知识库问答系统。


## 项目介绍

本项目利用大语言模型（LLM）结合检索增强生成技术（RAG），实现针对校园资料的智能问答。

用户可以上传PDF文件，系统自动解析文档内容，构建向量知识库，并基于知识库回答用户问题。


## 技术栈

### 大语言模型

- DeepSeek Chat API


### RAG框架

- LangChain
- FAISS


### Embedding模型

- BAAI/bge-small-zh-v1.5


### 文档处理

- PyPDF


### 前端

- Streamlit



## 系统架构


用户问题

↓

Embedding向量化

↓

FAISS向量检索

↓

获取相关文档片段

↓

LLM生成答案

↓

返回回答及原文来源



## 项目功能


### 1. PDF知识库构建

支持上传PDF文件：

- 学生手册
- 公司制度
- 产品文档

自动生成知识库。


### 2. 智能问答

支持自然语言提问：

例如：

> 奖学金申请条件是什么？


### 3. 多轮对话

支持连续上下文：

用户可以追问：

> 那挂科怎么办？


### 4. 来源追踪

回答同时展示：

- 文档页码
- 原始文本内容



## 项目运行


### 安装依赖

```bash
pip install -r requirements.txt
