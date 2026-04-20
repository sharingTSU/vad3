import os
import urllib.request
import ssl
import argparse
import hashlib

MODEL_URLS = {
    "github_main": "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx",
    "github_v4": "https://github.com/snakers4/silero-vad/raw/v4.0/src/silero_vad/data/silero_vad.onnx",
    "jsdelivr": "https://cdn.jsdelivr.net/gh/snakers4/silero-vad@master/src/silero_vad/data/silero_vad.onnx",
}


def calculate_md5(filepath):
    hash_md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


def download_model(url, save_path, timeout=60):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    print(f"\n尝试从以下地址下载:")
    print(f"  {url}")
    
    try:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        
        def progress_callback(block_num, block_size, total_size):
            downloaded = block_num * block_size
            if total_size > 0:
                percent = min(100, downloaded * 100 / total_size)
                mb_downloaded = downloaded / (1024 * 1024)
                mb_total = total_size / (1024 * 1024)
                print(f"\r下载进度: {percent:.1f}% ({mb_downloaded:.2f} MB / {mb_total:.2f} MB)", end="", flush=True)
        
        print("正在下载模型...")
        urllib.request.urlretrieve(url, save_path, progress_callback, context=ctx)
        
        print(f"\n✓ 下载完成!")
        print(f"  保存路径: {save_path}")
        
        file_size = os.path.getsize(save_path)
        print(f"  文件大小: {file_size / 1024:.1f} KB")
        
        if file_size < 100000:
            print(f"\n⚠  警告: 文件过小 ({file_size} bytes)，可能下载失败")
            if os.path.exists(save_path):
                os.remove(save_path)
            return False
        
        return True
        
    except Exception as e:
        print(f"\n✗ 下载失败: {e}")
        if os.path.exists(save_path):
            os.remove(save_path)
        return False


def download_from_multiple_sources(urls, save_path):
    for name, url in urls.items():
        print(f"\n{'=' * 50}")
        print(f"尝试源: {name}")
        print(f"{'=' * 50}")
        
        if download_model(url, save_path):
            print(f"\n{'=' * 50}")
            print("✓ 模型下载成功!")
            print(f"{'=' * 50}")
            return True
    
    return False


def main():
    parser = argparse.ArgumentParser(
        description="下载 Silero VAD ONNX 模型",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python download_model.py
  python download_model.py --output static/silero_vad.onnx
  python download_model.py --source github_v4
        """
    )
    
    parser.add_argument("--output", "-o", 
                       default="static/silero_vad.onnx",
                       help="保存路径 (默认: static/silero_vad.onnx)")
    
    parser.add_argument("--source", "-s",
                       choices=["github_main", "github_v4", "jsdelivr", "all"],
                       default="all",
                       help="下载源选择 (默认: all，依次尝试所有源)")
    
    args = parser.parse_args()
    
    print("=" * 50)
    print("Silero VAD 模型下载工具")
    print("=" * 50)
    print(f"目标路径: {args.output}")
    
    if os.path.exists(args.output):
        file_size = os.path.getsize(args.output)
        print(f"\n模型文件已存在:")
        print(f"  路径: {args.output}")
        print(f"  大小: {file_size / 1024:.1f} KB")
        
        response = input("\n是否覆盖? (y/n): ")
        if response.lower() != 'y':
            print("使用现有模型文件。")
            return
    
    if args.source == "all":
        urls = MODEL_URLS
    else:
        urls = {args.source: MODEL_URLS[args.source]}
    
    success = download_from_multiple_sources(urls, args.output)
    
    if success:
        print("\n" + "=" * 50)
        print("下一步:")
        print("=" * 50)
        print("1. 启动后端服务:")
        print("   uvicorn main:app --host 0.0.0.0 --port 8000 --reload")
        print("")
        print("2. 打开浏览器访问:")
        print("   http://localhost:8000")
        print("")
        print("3. 点击'开始'按钮开始录音测试")
        print("=" * 50)
    else:
        print("\n" + "=" * 50)
        print("✗ 所有下载源均失败")
        print("=" * 50)
        print("\n请手动下载模型:")
        print("")
        print("方法1: 浏览器直接下载")
        print("  - 打开: https://github.com/snakers4/silero-vad/blob/master/src/silero_vad/data/silero_vad.onnx")
        print("  - 点击 'View raw' 或 'Download' 按钮")
        print("  - 保存到: static/silero_vad.onnx")
        print("")
        print("方法2: 使用 wget/curl")
        print("  wget -O static/silero_vad.onnx \\")
        print("    https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx")
        print("")
        print("方法3: 在服务器上下载")
        print("  服务器运行:")
        print("    cd /path/to/vad3")
        print("    python download_model.py")
        print("=" * 50)


if __name__ == "__main__":
    main()
