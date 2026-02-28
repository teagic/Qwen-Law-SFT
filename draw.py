import json
import matplotlib.pyplot as plt

log_path = "saves/qwen3-4b/lora/sft/trainer_log.jsonl"

current_stepss = []
losses = []

with open(log_path, 'r', encoding='utf-8') as f:
    for line in f:
        if line.strip():
            data = json.loads(line)
            current_stepss.append(data["current_steps"])
            losses.append(data["loss"])

plt.figure(figsize=(10, 5))
plt.plot(current_stepss, losses, marker='o', linestyle='-', color='b', label='Training Loss')

plt.xlabel('Current_steps')
plt.ylabel('Loss')
plt.title('Training Loss Over Current_stepss')
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend()

output_image = "saves/qwen3-4b/lora/sft/loss_curve.png"
plt.savefig(output_image, dpi=300, bbox_inches='tight')