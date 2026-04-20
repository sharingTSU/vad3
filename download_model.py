import os
import urllib.request
import argparse

MODEL_URLS = {
    "silero_vad_v5": "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx",
    "silero_vad_v4": "https://github.com/snakers4/silero-vad/raw/v4.0/src/silero_vad/data/silero_vad.onnx",
}


def download_model(url, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    print(f"正在从 {url} 下载模型...")
    
    try:
        def progress_callback(block_num, block_size, total_size):
            downloaded = block_num * block_size
            percent = min(100, downloaded * 100 / total_size)
            print(f"\r下载进度: {percent:.1f}% ({downloaded / 1024:.1f} KB / {total_size / 1024:.1f} KB)", end="")
        
        urllib.request.urlretrieve(url, save_path, progress_callback)
        print(f"\n模型已保存到: {save_path}")
        return True
        
    except Exception as e:
        print(f"\n下载失败: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="下载 Silero VAD ONNX 模型")
    parser.add_argument("--version", type=str, default="v5", choices=["v4", "v5"],
                       help="模型版本 (v4 或 v5，默认 v5)")
    parser.add_argument("--output", type=str, default="static/silero_vad.onnx",
                       help="保存路径 (默认 static/silero_vad.onnx)")
    
    args = parser.parse_args()
    
    version_key = "silero_vad_v5" if args.version == "v5" else "silero_vad_v4"
    url = MODEL_URLS[version_key]
    
    print(f"Silero VAD 模型下载工具")
    print(f"=" * 40)
    print(f"版本: {args.version}")
    print(f"保存路径: {args.output}")
    print(f"=" * 40)
    
    if os.path.exists(args.output):
        response = input(f"文件 {args.output} 已存在，是否覆盖? (y/n): ")
        if response.lower() != 'y':
            print("取消下载")
            return
    
    success = download_model(url, args.output)
    
    if success:
        print("\n下载完成! 现在可以启动服务了。")
        print("\n启动命令:")
        print("  uvicorn main:app --host 0.0.0.0 --port 8000 --reload")
    else:
        print("\n下载失败，请检查网络连接。")
        print(f"或者手动从以下地址下载模型并保存到 {args.output}:")
        print(f"  {url}")


if __name__ == "__main__":
    main()
