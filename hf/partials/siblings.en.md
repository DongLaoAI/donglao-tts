## Which version do I need?

| You have | Use | Size |
|---|---|---|
| A **GPU**, or you need the best quality, or run a server | [{{BASE}}](https://huggingface.co/{{BASE}}) (PyTorch) | 1.8 GiB |
| **CPU** only, Python, no PyTorch wanted | [{{BASE}}-onnx](https://huggingface.co/{{BASE}}-onnx) (ONNX) | 464 MiB |
| **CPU** only, C++, or you need the lightest | [{{BASE}}-f16-gguf](https://huggingface.co/{{BASE}}-f16-gguf) (GGUF f16, recommended) | 77 MiB |
| Even smaller and faster | [{{BASE}}-q8_0-gguf](https://huggingface.co/{{BASE}}-q8_0-gguf) (GGUF q8_0) | 60 MiB |
| Reference precision | [{{BASE}}-f32-gguf](https://huggingface.co/{{BASE}}-f32-gguf) (GGUF f32) | 152 MiB |

Each repo is self-contained: use one format and download only that one (the GGUF and ONNX examples never pull PyTorch). Download several at once: `donglaotts download {{BASE}} --formats pytorch,onnx,f16-gguf`.
