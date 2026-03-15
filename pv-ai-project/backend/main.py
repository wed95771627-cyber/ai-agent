from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from model import get_local_model
from rag import incremental_update_db, rag_query_with_source
from tools import pv_device_info, pv_fault_case
import json
import os

app = FastAPI()
# 允许跨域（前端访问）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 初始化本地模型
llm = get_local_model()

# 1. 上传文档（增量更新）
@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    try:
        # 保存文件到docs目录
        file_path = os.path.join("./docs", file.filename)
        with open(file_path, "wb") as f:
            f.write(await file.read())
        # 增量更新向量库
        result = incremental_update_db(file_path)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# 2. RAG问答 + 引用溯源
@app.post("/api/rag")
async def rag_qa(data: dict):
    try:
        query = data.get("query")
        # 获取上下文和溯源信息
        rag_result = rag_query_with_source(query)
        context = rag_result["context"]
        sources = rag_result["sources"]
        
        # 调用本地模型生成回答
        final_prompt = f"基于以下上下文回答问题，语言简洁专业：\n上下文：{context}\n问题：{query}\n回答："
        final = llm.create_completion(final_prompt, max_tokens=512)
        answer = final["choices"][0]["text"]
        
        return {
            "answer": answer,
            "sources": sources  # 返回溯源信息
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# 3. 工具调用（设备/故障查询）
@app.post("/api/tool")
async def tool_call(data: dict):
    try:
        tool_type = data.get("tool")
        params = data.get("params")
        if tool_type == "device":
            result = pv_device_info(params.get("device_id"))
        elif tool_type == "fault":
            result = pv_fault_case(params.get("fault_code"))
        else:
            result = "不支持的工具类型"
        return {"result": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    # 创建docs目录
    if not os.path.exists("./docs"):
        os.makedirs("./docs")
    # 启动服务
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)