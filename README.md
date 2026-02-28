# Qwen法律微调
本项目旨在对 Qwen3-4B-Instruct-2507 模型进行法律领域的微调，以提升其在法律文本处理和理解方面的能力。

## 相关技术
- Qwen3-4B-Instruct-2507 模型： Qwen3-4B-Instruct-2507 是Qwen3系列中的一个SFT版本，具有4B参数，采用了先进的Transformer架构，上下文长度原生支持262,144，适用于多种自然语言处理任务。
- LoRA技术： LoRA（Low-Rank Adaptation）是一种高效的模型微调技术，通过引入低秩矩阵来减少微调过程中需要更新的参数数量，从而降低计算资源需求。LoRA在保持模型原有能力的前提下，实现了任务特定的高效适应。 
- LLaMA-Factory： LLaMA-Factory是一个用于大模型微调的工具，支持多种微调方法，如LoRA微调、全量微调（full）以及冻结微调（freeze）等。它提供了灵活的配置选项，方便用户根据需求进行模型调优。 

## 数据预处理
- 数据集地址：https://huggingface.co/datasets/ShengbinYue/DISC-Law-SFT
- 对数据进行预处理
```bash
import json
with open('DISC-Law-SFT-Pair-QA-released.jsonl','r') as f:
     json_objects=[ json.loads(line) for i ,line in enumerate(f) if i<2000 ]
with open('DISC_train.json','w') as f:
     json.dump(json_objects,f,indent=4,ensure_ascii=False)

```
## 克隆LLaMA Factory仓库
- 仓库地址 https://github.com/hiyouga/LLaMA-Factory
- 克隆并安装依赖的linux命令
```bash
git clone --depth 1 https://github.com/hiyouga/LlamaFactory.git
cd LlamaFactory
pip install -e .
pip install -r requirements/metrics.txt
```
## 配置数据集
- 将数据放到data目录下
- 在data的data_info.json中注册数据集信息，添加如下信息
```bash
    "DISC_train": {
    "file_name": "DISC-Law-SFT/DISC_train.json",
    "columns": {
      "prompt": "input",
      "response": "output"
    }
  }
```
## 下载模型文件
- 执行命令
```bash
modelscope download --model Qwen/Qwen3-4B-Instruct-2507 --local_dir qwen3-4b-instruct
```
## 配置训练yaml文件
- yaml文件位于 examples/train_lora/qwen3_lora_sft.yaml
- 配置代码块：qwen3_lora_sft.yaml
## 执行训练命令
```bash
llamafactory-cli train examples/train_lora/qwen3_lora_sft.yaml
```
## 推理
- 找到saves文件夹中想推理的checkpoint
- 修改yaml文件，位于 examples/inference/qwen3_lora_sft.yaml
```bash
model_name_or_path: qwen3-4b-instruct
adapter_name_or_path: saves/qwen3-4b/lora/sft/checkpoint-224
template: qwen3_nothink
infer_backend: huggingface  # choices: [huggingface, vllm, sglang, ktransformers]
trust_remote_code: true
```
- 执行推理命令 
```bash
llamafactory-cli webchat examples/inference/qwen3_lora_sft.yaml
```
- 推理结果实例
  
  <img src="result.png" alt="outline" width="1000"/>
## 训练曲线可视化
- 训练过程中，LLaMA-Factory会将训练日志以jsonl格式保存在指定路径（如saves/qwen3-4b/lora/sft/trainer_log.jsonl）。我们可以通过读取这些日志文件来提取训练损失和当前步骤数，并使用Matplotlib库绘制训练曲线。可通过示例代码（draw.py），用于从日志文件中提取数据并绘制训练损失曲线。 
- 训练曲线如图
  
  <img src="loss.png" alt="outline" width="600"/>
