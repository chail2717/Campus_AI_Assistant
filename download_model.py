from modelscope import snapshot_download


model_dir = snapshot_download(
    "AI-ModelScope/bge-small-zh-v1.5"
)

print("模型下载完成：")
print(model_dir)