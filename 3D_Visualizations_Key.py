import matplotlib.pyplot as plt
import numpy as np
import torch

# key_states = torch.load("/data/Duquant_PreRoPE/save_tensors_kv/key_states_reorder_layer_11_sample_82.pt")
key_states = torch.load("/mnt/jxl/data/DuQuant_PreRoPE/save_tensors_kv/DuQuant_key_states_layer_11_sample_82.pt")
# key_states = torch.load("/data/Duquant_PreRoPE/save_tensors_kv/key_states_Du_layer_11_sample_82.pt")

# For RotateKV and Duquant
# (bsz, num_key_value_heads, q_len, head_dim) = key_states.shape
# key_states = key_states.transpose(1, 2).view(q_len, num_key_value_heads * head_dim)[2048,:].cpu().numpy()

# For Duquant-PreRoPE
bsz = 1
num_key_value_heads = 8
q_len = 2048
head_dim = 128
key_states = key_states.view(bsz, num_key_value_heads, q_len, head_dim)

head_id = 7                #1, 2, 30, 31
k = key_states[0, head_id, :2048, :].cpu().numpy()
k = np.abs(k)
tokens, channels = k.shape
x = np.arange(tokens)
y = np.arange(channels)
X, Y = np.meshgrid(x, y)

fig = plt.figure(figsize=(6, 6))
ax = fig.add_subplot(111, projection='3d')

surf = ax.plot_surface(X, Y, k.T, cmap='coolwarm')

z_min, z_max = k.min(), k.max()
print(z_min)
print(z_max)
# margin = (z_max - z_min) * 0.05  # 添加10%的边距
# ax.set_zlim(z_min - margin, z_max + margin)

ax.set_xlabel('Token', labelpad=3)
ax.set_ylabel('Channel', labelpad=3)

plt.tight_layout()
plt.savefig("./imgs/DuQuant_plus_plus_layer_11_head_7.png")
# plt.savefig("./imgs/RoKV_layer_11_head_31.png")
# plt.savefig("./imgs/RoKV_layer_11_head_31.png")
# plt.savefig("./imgs/Du_layer_11_head_30.png")
# plt.savefig("./imgs/layer_11_head_{head_id}.png")
plt.show()