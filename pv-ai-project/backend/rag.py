from langchain.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
import pandas as pd
import os
import hashlib

# 初始化嵌入模型和向量库
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
CHROMA_DIR = "./chroma_db"
DOCS_DIR = "./docs"
# 记录已加载的文档（避免重复）
INDEX_FILE = "./indexed_docs.txt"

# 初始化向量库
def init_chroma():
    if os.path.exists(CHROMA_DIR):
        return Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)
    else:
        return Chroma.from_documents([], embeddings, persist_directory=CHROMA_DIR)

# 加载单个文档
def load_document(file_path: str):
    """根据文件后缀加载文档，保留元数据（文件名/页码）"""
    file_name = os.path.basename(file_path)
    if file_path.endswith(".pdf"):
        loader = PyPDFLoader(file_path)
        docs = loader.load_and_split()
        # 给PDF文档添加页码和文件名元数据
        for i, doc in enumerate(docs):
            doc.metadata["source"] = file_name
            doc.metadata["page"] = i + 1
    elif file_path.endswith(".docx"):
        loader = Docx2txtLoader(file_path)
        docs = loader.load()
        for doc in docs:
            doc.metadata["source"] = file_name
            doc.metadata["page"] = "N/A"
    elif file_path.endswith(".txt"):
        loader = TextLoader(file_path)
        docs = loader.load()
        for doc in docs:
            doc.metadata["source"] = file_name
            doc.metadata["page"] = "N/A"
    elif file_path.endswith(".xlsx") or file_path.endswith(".xls"):
        df = pd.read_excel(file_path)
        text = df.to_string(index=False)
        docs = [{"page_content": text, "metadata": {"source": file_name, "page": "N/A"}}]
    else:
        raise ValueError(f"不支持的格式: {file_path}")
    return docs

# 增量更新向量库（核心）
def incremental_update_db(file_path: str):
    """只新增未加载过的文档，不重复构建"""
    # 读取已索引的文档列表
    indexed_docs = set()
    if os.path.exists(INDEX_FILE):
        with open(INDEX_FILE, "r", encoding="utf-8") as f:
            indexed_docs = set(f.read().splitlines())
    
    file_name = os.path.basename(file_path)
    # 生成文件唯一标识（避免重复）
    file_hash = hashlib.md5(open(file_path, "rb").read()).hexdigest()
    file_key = f"{file_name}_{file_hash}"
    
    if file_key in indexed_docs:
        return {"status": "success", "msg": f"{file_name} 已存在，跳过"}
    
    # 加载文档并切分
    docs = load_document(file_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    splits = splitter.split_documents(docs)
    
    # 增量添加到向量库
    db = init_chroma()
    db.add_documents(splits)
    db.persist()
    
    # 记录已索引的文档
    with open(INDEX_FILE, "a", encoding="utf-8") as f:
        f.write(f"{file_key}\n")
    
    return {"status": "success", "msg": f"{file_name} 增量更新完成", "count": len(splits)}

# RAG查询 + 引用溯源（核心）
def rag_query_with_source(query: str):
    db = init_chroma()
    retriever = db.as_retriever(search_kwargs={"k": 3})
    # 获取带元数据的相关文档
    relevant_docs = retriever.get_relevant_documents(query)
    
    # 整理回答和溯源信息
    context = []
    sources = []
    for i, doc in enumerate(relevant_docs):
        context.append(doc.page_content)
        sources.append({
            "source": doc.metadata["source"],
            "page": doc.metadata["page"],
            "content": doc.page_content[:100] + "..." if len(doc.page_content) > 100 else doc.page_content
        })
    
    return {
        "context": "\n".join(context),
        "sources": sources  # 溯源信息
    }