import os
import shutil
import subprocess
import sys
import importlib.metadata

def get_gpu_info_str():
    """获取格式化的 GPU 状态字符串"""
    try:
        import torch
        if not torch.cuda.is_available():
            return "⚠️ 未检测到 GPU (正在使用 CPU)"
        
        props = torch.cuda.get_device_properties(0)
        vram_total = props.total_memory / 1024**3
        vram_allocated = torch.cuda.memory_allocated(0) / 1024**3
        vram_reserved = torch.cuda.memory_reserved(0) / 1024**3
        
        usage_percent = (vram_reserved / vram_total) * 100
        
        status = (
            f"🏷️ 型号: {props.name}\n"
            f"💾 显存: {vram_reserved:.2f} GB / {vram_total:.2f} GB ({usage_percent:.1f}%)\n"
            f"⚡ 实际占用: {vram_allocated:.2f} GB"
        )
        return status
    except Exception as e:
        return f"❌ 获取失败: {str(e)}"

def check_env_versions():
    """打印关键依赖版本"""
    print("\n📊 [0/5] 正在检查当前环境依赖版本...")
    deps = ["gradio", "funasr", "modelscope", "torch", "uvicorn", "websockets", "pydantic", "peft"]
    for dep in deps:
        try:
            ver = importlib.metadata.version(dep)
            print(f"   🔹 {dep.ljust(12)}: {ver}")
        except Exception:
            print(f"   🔸 {dep.ljust(12)}: 未安装")
    print("-" * 40)

def install_dependencies():
    """检测并安装所需依赖"""
    print("🚀 [1/5] 正在检查运行环境...")
    
    # 1. 基础依赖与环境修复 (Gradio, Uvicorn, Websockets)
    # 无论如何都执行，确保版本兼容
    print("   🔧 正在优化依赖环境...")
    try:
        base_pkgs = [
            "gradio>=5.0.0",   
            "uvicorn>=0.30.0", 
            "websockets>=11.0.3",
            # 关键：将模型运行必须的库提取到这里，确保一定会安装
            "torch", "torchaudio", "ffmpeg-python", "modelscope", 
            "huggingface_hub", "transformers", "peft", "omegaconf"
        ]
        # 使用 pip install 一次性安装所有基础包
        cmd = [sys.executable, "-m", "pip", "install", "-q"] + base_pkgs
        subprocess.check_call(cmd)
        print("   ✅ 基础依赖库已安装/更新。")
    except Exception as e:
        print(f"   ⚠️ 依赖安装遇到问题: {e}")
        return False

    # 2. 检查 ffmpeg
    if shutil.which("ffmpeg") is None:
        print("   📦 正在安装系统级 ffmpeg...")
        os.system("apt-get install -y ffmpeg")

    # 3. 检查 FunASR
    # 即使已安装，也建议确保是较新版本。但为了节省时间，只有未安装时才拉取 GitHub 版
    try:
        import funasr
        print(f"   ✅ FunASR 已安装")
    except ImportError:
        print("   📦 正在安装 FunASR 开发版 (从 GitHub)...")
        try:
            subprocess.check_call([
                sys.executable, "-m", "pip", "install", "-q", 
                "git+https://github.com/modelscope/FunASR.git"
            ])
            print("   ✅ FunASR 安装完成。")
        except subprocess.CalledProcessError:
            print(f"   ❌ FunASR 安装失败，请检查网络连接。")
            return False
    
    print("   ✅ 环境依赖准备就绪。")
    return True