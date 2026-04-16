# VidCapBench-AE 评估工具包（中文整理版）
本文件夹是**独立可运行**的 VidCapBench-AE 评估工具包，提取自原版 `eval_scripts/VidCapBench-AE` 目录。

---

## 一、环境要求
1. **预装 Python 3.11**
2. **强烈建议在虚拟环境中执行所有操作**

---

## 二、依赖安装步骤
### 1. 激活虚拟环境
```bash
conda activate 你的虚拟环境名
```

### 2. 安装核心深度学习库（CUDA 12.4）
```bash
pip install torch==2.6.0 torchaudio==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
```

### 3. 安装 NLP 相关依赖
```bash
pip install transformers==4.57.0 qwen-omni-utils accelerate
```

### 4. 安装 Flash-Attention 2.7.3
#### 方式1：直接pip安装（推荐）
```bash
pip install flash-attn==2.7.3
```
#### 方式2：手动安装（安装失败时使用）
前往 [官方发布页](https://github.com/Dao-AILab/flash-attention/releases/tag/v2.7.3) 下载对应 `.whl` 文件，执行：
```bash
pip install 下载的whl文件路径
```

### 5. 安装系统依赖 ffmpeg
```bash
sudo apt update && sudo apt install -y ffmpeg
```

### 如果还差对应的库文件
可到论文的[项目](https://github.com/HVision-NKU/ASID-Caption.git)查找需要的库
> 补充：若使用 `device_map=auto` 加载模型，必须安装 `accelerate`

---

## 三、工具包包含文件
| 文件路径 | 用途 |
|--------|------|
| `data/VidCapBench-AE_QA.jsonl` | 评估专用官方问答对数据 |
| `eval.py` | 评估主程序（命令行入口） |
| `eval_resume.py` | 断点续跑封装脚本 |
| `run_eval.sh` | 标准评估执行脚本 |
| `run_resume.sh` | 断点续跑执行脚本 |


---

## 四、输入文件要求
输入的**描述文本（caption）** 必须是 `JSONL` 格式：**每行一个JSON对象**。

### 1. 支持的描述字段
- `model_generation`
- `caption`

### 2. 支持的视频标识字段（用于匹配问答对）
- `video_id`
- `video_dir`
- `video_path`

> 匹配规则：工具会自动通过上述字段匹配视频与问答对

---

## 五、评判模型配置
· 目前使用的是硬编码，即在eval.py中写好了模型路径

## 六、执行评估
### 1. 快速测试（仅评估10条样本），不懂的话可以让ai分析一下脚本
```bash
bash run_eval.sh --caption-path /path/to/model_caption.jsonl 
```

### 2. 原生Python命令执行（等价于上面的脚本）
```bash
python eval.py \
  --caption_path /path/to/model_caption.jsonl \
  --qa_path ./data/VidCapBench-AE_QA.jsonl \
  --output_dir ./output \
```

---

## 七、断点续跑评估
若已存在 `*_pred_ans.jsonl` / `*_pred_correctness.jsonl` 文件，可跳过已完成部分，仅执行缺失任务。

### 1. 默认续跑（仅补全**正确性判断**）
```bash
bash run_resume.sh --output-dir ./output
```

### 2. 全量续跑（补全**答案生成+正确性判断**）
```bash
bash run_resume.sh --all --output-dir ./output
```

---

## 八、输出文件说明
以输入文件 `model_caption.jsonl` 为例，评估完成后会在输出目录生成4个文件：
1. `model_caption_pred_ans.jsonl`：模型预测答案
2. `model_caption_pred_correctness.jsonl`：答案正确性判断结果
3. `model_caption_results.json`：评估指标汇总
4. `model_caption_results.log`：评估日志


## 九、重要注意事项
1. `generate_caption-test.py` 已完成适配，但**未验证执行效果**，无法保证成功运行
2. 当前 `generate_caption.py` **仅支持在 qwen2.5Omni 模型上生成描述文本**