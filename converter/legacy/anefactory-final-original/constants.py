class Constants:
    in_prefill = True
    maxSeqLen = 2048
    llama_path = "<VOLUME>/torchModels/Llama-3.2-3B-Instruct"
    @classmethod
    def llamaSafeTensorPath(cls):
        return cls.llama_path + "/model.safetensors"
    # llama_gguf_path = "<VOLUME>/torchModels/Llama-3.2-1B-Instruct-Q8_0.gguf"
    llama_gguf_path = "<VOLUME>/torchModels/grapevine-AI.Llama-3.2-1B-Instruct-GGUF/Japanese-Llama-3.2-1B-Instruct-BF16.gguf"
    qwen3_path = "<VOLUME>/torchModels/Qwen3-0.6B"
    @classmethod
    def qwen3SafeTensorPath(cls):
        return cls.qwen3_path + "/model.safetensors"