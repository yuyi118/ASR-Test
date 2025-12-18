import os
import sys
import importlib.util
import time
import torch
import torchaudio
import math
import numpy as np
# 引用同目录下的 utils.py
from utils import check_env_versions, install_dependencies, get_gpu_info_str

# -----------------------------------------------------------------------------
# 配置区域
# -----------------------------------------------------------------------------
ASR_MODEL_ID = "FunAudioLLM/Fun-ASR-Nano-2512"
VAD_MODEL_ID = "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch" # 标准中文 VAD 模型
DEVICE = "cuda"
MODEL_FILE_NAME = "nano_model.py"

# -----------------------------------------------------------------------------
# 1. 模型加载逻辑
# -----------------------------------------------------------------------------
def load_models():
    """加载 ASR 和 VAD 模型"""
    models = {"asr": None, "vad": None}
    
    print("📥 [3/5] 正在初始化模型组件...")
    
    # --- 1.1 环境准备 ---
    try:
        import site
        site.main()
        from funasr import AutoModel
    except ImportError:
        print("   ⚠️ 模块加载异常，请尝试重启 Runtime。")
        return None

    # --- 1.2 加载 VAD 模型 ---
    print(f"   ⚙️ 正在加载 VAD 模型: {VAD_MODEL_ID}...")
    try:
        # VAD 模型通常比较小，直接加载即可
        models["vad"] = AutoModel(
            model=VAD_MODEL_ID,
            device=DEVICE,
            disable_update=True,
            log_level="ERROR" # 减少日志干扰
        )
        print("   ✅ VAD 模型加载成功！")
    except Exception as e:
        print(f"   ❌ VAD 模型加载失败: {e}\n   (系统将回退到硬切片模式)")

    # --- 1.3 加载 ASR Nano 模型 ---
    print(f"   ⚙️ 正在加载 ASR 模型: {ASR_MODEL_ID}...")
    
    # 注册自定义代码
    try:
        if not os.path.exists(MODEL_FILE_NAME):
             print(f"   ❌ 错误: 找不到 {MODEL_FILE_NAME}。请确保该文件已上传到当前目录。")
             return None
             
        spec = importlib.util.spec_from_file_location("nano_model_module", f"./{MODEL_FILE_NAME}")
        module = importlib.util.module_from_spec(spec)
        sys.modules["nano_model_module"] = module
        spec.loader.exec_module(module)
    except Exception as e:
        print(f"   ⚠️ 强制注册遇到警告: {e}")

    try:
        models["asr"] = AutoModel(
            model=ASR_MODEL_ID,
            trust_remote_code=True,
            remote_code=f"./{MODEL_FILE_NAME}", 
            device=DEVICE,
            hub="hf",
            disable_update=True,
        )
        print("   ✅ ASR 模型加载成功！")
    except Exception as e:
        print(f"   ❌ ASR 模型加载失败: {e}")
        return None

    return models

# -----------------------------------------------------------------------------
# 2. 核心推理逻辑 (VAD + 动态切分)
# -----------------------------------------------------------------------------

def infer_segment(model, segment_path, language):
    """识别单个音频片段"""
    try:
        res = model.generate(
            input=[segment_path],
            cache={},
            language=language,
            use_itn=True,
            batch_size=1,
        )
        
        raw_text = str(res)
        if isinstance(res, list) and len(res) > 0:
            item = res[0]
            if isinstance(item, dict) and "text" in item:
                raw_text = item["text"]
            else:
                raw_text = str(item)
        
        return raw_text.replace("<|zh|>", "").replace("<|en|>", "").replace("<|emoji|>", "").strip()
    except Exception as e:
        print(f"      ❌ 片段识别失败: {e}")
        return ""

def merge_vad_segments(vad_segments, max_duration_ms=50000):
    """
    智能合并 VAD 片段
    vad_segments: [[start_ms, end_ms], ...]
    max_duration_ms: 目标最大切片长度 (默认50秒)
    返回: [[merged_start, merged_end], ...]
    """
    if not vad_segments:
        return []

    merged = []
    current_start = vad_segments[0][0]
    current_end = vad_segments[0][1]

    for i in range(1, len(vad_segments)):
        next_start = vad_segments[i][0]
        next_end = vad_segments[i][1]
        
        # 如果合并后长度还没超过最大限制，就继续合并
        if (next_end - current_start) < max_duration_ms:
            current_end = next_end
        else:
            # 超过了，保存当前片段，开启新片段
            merged.append([current_start, current_end])
            current_start = next_start
            current_end = next_end
    
    # 保存最后一个片段
    merged.append([current_start, current_end])
    return merged

def inference(models, audio_path, language="auto"):
    if not audio_path:
        return "⚠️ 请先录音或上传音频文件"
    
    asr_model = models["asr"]
    vad_model = models["vad"]
    
    temp_dir = "temp_chunks_vad"
    os.makedirs(temp_dir, exist_ok=True)

    try:
        # 1. 基础信息分析
        info = torchaudio.info(audio_path)
        sample_rate = info.sample_rate
        duration_s = info.num_frames / sample_rate
        print(f"🎤 音频分析: {duration_s:.1f}秒, 采样率 {sample_rate}Hz")

        # 2. 短音频直接处理 (<50s)
        if duration_s < 50:
            return infer_segment(asr_model, audio_path, language)

        # 3. 长音频处理
        print(f"🔪 长音频处理模式启动...")
        
        segments_to_process = [] # 存储 [[start_ms, end_ms], ...]
        
        if vad_model:
            print("   🔍 正在运行 VAD (语音活动检测) 寻找自然停顿点...")
            try:
                # VAD 推理
                vad_res = vad_model.generate(input=audio_path)
                # 解析 VAD 结果, 格式通常为 [{'value': [[beg, end], ...]}]
                raw_segments = []
                if isinstance(vad_res, list) and len(vad_res) > 0:
                    if "value" in vad_res[0]:
                        raw_segments = vad_res[0]["value"]
                    elif len(vad_res[0]) == 2: # 某些版本的 fallback
                         raw_segments = vad_res
                
                if raw_segments:
                    print(f"   ✅ VAD 检测到 {len(raw_segments)} 个语音片段，正在智能合并...")
                    # 智能合并：把细碎的句子拼成 40-50秒 的长段，减少 I/O 开销，同时保证不切断句子
                    segments_to_process = merge_vad_segments(raw_segments, max_duration_ms=45000)
                    print(f"   📦 合并为 {len(segments_to_process)} 个处理单元 (基于静音切分)")
                else:
                    print("   ⚠️ VAD 未检测到有效语音，尝试处理全长...")
                    segments_to_process = [[0, int(duration_s * 1000)]]
            except Exception as e:
                print(f"   ⚠️ VAD 运行失败 ({e})，回退到定长切分...")
                # Fallback: 每 45秒切一刀
                total_ms = int(duration_s * 1000)
                step = 45000
                segments_to_process = [[i, min(i+step, total_ms)] for i in range(0, total_ms, step)]
        else:
             # 无 VAD 模型时的 Fallback
             total_ms = int(duration_s * 1000)
             step = 45000
             segments_to_process = [[i, min(i+step, total_ms)] for i in range(0, total_ms, step)]

        # 4. 执行切片推理
        full_text = []
        waveform, _ = torchaudio.load(audio_path) # 加载一次内存
        
        total_chunks = len(segments_to_process)
        for idx, (start_ms, end_ms) in enumerate(segments_to_process):
            # 转换为帧
            start_frame = int(start_ms * sample_rate / 1000)
            end_frame = int(end_ms * sample_rate / 1000)
            
            # 边界保护
            start_frame = max(0, start_frame)
            end_frame = min(waveform.shape[1], end_frame)
            
            if end_frame - start_frame < 100: # 忽略太短的
                continue

            # 提取音频
            chunk_wav = waveform[:, start_frame:end_frame]
            chunk_path = os.path.join(temp_dir, f"chunk_{idx:04d}.wav")
            torchaudio.save(chunk_path, chunk_wav, sample_rate)
            
            print(f"   ▶️ [{idx+1}/{total_chunks}] 识别片段 ({start_ms/1000:.1f}s - {end_ms/1000:.1f}s)...")
            text = infer_segment(asr_model, chunk_path, language)
            
            if text:
                full_text.append(text)
            
            # 清理
            os.remove(chunk_path)
            if idx % 5 == 0: # 偶尔清理显存
                torch.cuda.empty_cache()

        final_res = "".join(full_text) # 中文通常不加空格，英文可能需要 " ".join
        return final_res

    except Exception as e:
        import traceback
        traceback.print_exc()
        return f"❌ 处理流程出错: {str(e)}"
    finally:
        # 清理临时文件夹
        if os.path.exists(temp_dir):
            try:
                for f in os.listdir(temp_dir):
                    os.remove(os.path.join(temp_dir, f))
                os.rmdir(temp_dir)
            except: 
                pass

# -----------------------------------------------------------------------------
# 3. 主程序与界面构建
# -----------------------------------------------------------------------------
def main():
    check_env_versions()
    if not install_dependencies(): return
    
    # 加载模型包
    models = load_models()
    if models is None or models["asr"] is None: 
        print("❌ 核心模型加载失败，无法启动。")
        return

    print("🌐 [4/5] 正在启动 Web 界面...")
    import gradio as gr
    
    def ui_wrapper(audio, lang):
        start_time = time.time()
        text_res = inference(models, audio, lang)
        end_time = time.time()
        
        cost_time = end_time - start_time
        gpu_res = get_gpu_info_str()
        
        final_output = f"{text_res}\n\n(⏱️ 总耗时: {cost_time:.1f}秒)"
        return final_output, gpu_res

    with gr.Blocks(title="🌶️ 四川话识别系统 (VAD增强版)", theme="soft") as demo:
        gr.Markdown("### 🌶️ 四川话识别系统 (VAD 智能断句版)")
        gr.Markdown(
            "**技术升级：**\n"
            "✅ **VAD 智能断句**：加载了 `fsmn-vad` 模型，自动检测语音停顿，在句子间隙进行切分。\n"
            "✅ **完美支持长录音**：20分钟+ 的长音频也能保持句子完整，不再出现断词现象。"
        )
        
        with gr.Row():
            with gr.Column(scale=1):
                audio_input = gr.Audio(sources=["microphone", "upload"], type="filepath", label="🗣️ 请讲四川话 (或上传长录音)")
                lang_input = gr.Radio(["auto", "zh", "en"], label="🌐 语言设置", value="auto")
                submit_btn = gr.Button("🚀 开始识别", variant="primary", size="lg")
            
            with gr.Column(scale=1):
                gpu_output = gr.Textbox(
                    label="🖥️ GPU 显存状态", 
                    value=get_gpu_info_str(),
                    lines=3,
                    interactive=False
                )
                text_output = gr.Textbox(
                    label="📝 识别结果", 
                    lines=15,
                    # show_copy_button=True  <-- 已移除此行以修复兼容性问题
                )

        submit_btn.click(
            fn=ui_wrapper,
            inputs=[audio_input, lang_input],
            outputs=[text_output, gpu_output]
        )
    
    print("🚀 服务已准备就绪，点击下方链接访问。")
    demo.launch(share=True, debug=True)

if __name__ == "__main__":
    main()
