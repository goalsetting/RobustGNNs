import random

import numpy
import numpy as np
import torch
import torch_geometric

import torch
import random

def shuffle_labels(label_tensor, idx_train, percentage):
    num_train_samples = len(idx_train)
    num_samples_to_shuffle = int(num_train_samples * percentage)

    # 获取需要打乱的索引
    shuffle_indices = random.sample(range(num_train_samples), num_samples_to_shuffle)

    # 复制标签张量
    shuffled_labels = label_tensor.clone()

    # 打乱标签
    for idx in shuffle_indices:
        original_label = label_tensor[idx_train[idx]]
        new_label = original_label
        while new_label == original_label:
            new_label = random.choice(label_tensor.unique())
        shuffled_labels[idx_train[idx]] = new_label

    return shuffled_labels

# 示例用法
# 假设 label_tensor 是你的标签向量，idx_train 是训练索引，percentage 是需要打乱的百分比
# label_tensor 和 idx_train 应该是 PyTorch 张量或列表

# 例如：
# label_tensor = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
# idx_train = [0, 2, 4, 6, 8]  # 示例的训练索引
# percentage = 0.5  # 示例的打乱百分比

# 调用函数
# new_labels = shuffle_labels(label_tensor, idx_train, percentage)

#这个函数为噪声实验函数，鲁棒性实验还包括低标标签率，可在Main函数中调节

#随机减边，在读取数据操作时加入
def inject_adjnosie(graph,r):
    ran = random.sample(range(0, len(graph)), int(len(graph)*r))
    for i in ran:
        tmp = graph[i]
        for jj in tmp:
            graph[jj].remove(i)
        graph[i]=[]
    return graph

def inject_edgenoise(edge_index,edge_ratio):
    # 随机选择边
    num_edges = edge_index.size(1)
    num_to_remove = int(num_edges * edge_ratio)
    ran = random.sample(range(0, num_edges), int(num_edges*(1-edge_ratio)))
    edge_index = edge_index[:,np.stack(ran)]
    return edge_index

#随机生成边，在读取数据是操作
def inject_adjnosie2(graph,r):
    ran = random.sample(range(0, len(graph)), int(len(graph)*r))
    for i in ran:
        tmp = graph[i]
        for j in range(len(tmp)):
            graph[tmp[j]].remove(i)
        graph[i] = random.sample(range(0, len(graph)), random.randint(0,int(len(graph)*r)))
        for jj in range(len(graph[i])):
            if i not in graph[graph[i][jj]]:
               graph[graph[i][jj]].append(i)
    return graph

#随机掩盖特征节点，在读取数据后操作
def drop_feature(x, drop_prob):
    drop_mask = torch.empty(
        (x.size(1), ),
        dtype=torch.float32,
        device=x.device).uniform_(0, 1) < drop_prob
    x = x.clone()
    x[:, drop_mask] = 0

    return x

#节点特征噪声得到注入，在读取数据后操作
def attack_feature(features, noise_level=0.1):
    # 生成符合正态分布的噪声
    noise = torch.randn(features.shape) * noise_level

    # 对节点特征应用噪声攻击
    attacked_features = features + noise.to(features.device)
    return attacked_features

def add_random_edges(edge_index, num_nodes, p_add):
    """
        在给定的边索引中随机添加边
        Args:
        - edge_index: 边索引张量，形状为 (2, num_edges)
        - num_nodes: 图中节点的数量
        - p_add: 每对节点添加边的概率

        Returns:
        - new_edge_index: 添加边后的边索引张量
        """
    # 生成所有可能的节点对
    i, j = torch.meshgrid(torch.arange(num_nodes), torch.arange(num_nodes))
    i, j = i.flatten(), j.flatten()

    # 随机添加边
    mask = (i < j) & (torch.rand(i.size()) < p_add)
    new_edge_index = torch.stack([i[mask], j[mask]], dim=0).to(edge_index.device)

    # 将新的边索引张量与原始边索引张量拼接
    new_edge_index = torch.cat([edge_index, new_edge_index], dim=1)

    return new_edge_index


def remove_random_edges(edge_index, p_remove):
    """
    在给定的边索引中随机删除边
    Args:
    - edge_index: 边索引张量，形状为 (2, num_edges)
    - p_remove: 每条边被删除的概率

    Returns:
    - new_edge_index: 删除边后的边索引张量
    """
    # 随机选择要删除的边
    mask = torch.rand(edge_index.size(1)) >= p_remove
    new_edge_index = edge_index[:, mask]

    return new_edge_index