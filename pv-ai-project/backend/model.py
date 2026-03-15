from llama_cpp import Llama

def get_local_model():
    llm = Llama(
        model_path="./qwen-1.8b-chat.gguf",
        n_ctx=2048,
        n_threads=4,
        temperature=0.1
    )
    return llm