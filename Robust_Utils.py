import torch
import torch.nn.functional as F
from utilstools.utils2 import load_adjs_k


def adjacency_matrix_to_binary_tensor(adj_matrix):
    """
    将输入的邻接矩阵转化为0，1张量，其中大于0的值转换为1
    """
    tensor = torch.tensor(adj_matrix, dtype=torch.float32)
    binary_tensor = (tensor > 0).float()
    return binary_tensor

def union_adjacency_matrices(adj,k):
    """
    快速求多个邻接矩阵的并集
    """
    adj_matrices = load_adjs_k(adj.fill_diagonal_(0), k=k)
    tensor_list = [adjacency_matrix_to_binary_tensor(matrix) for matrix in adj_matrices]
    union_matrix = torch.zeros_like(tensor_list[0])
    if len(tensor_list) == 1:
        return tensor_list[0]
    else:
        for tensor in tensor_list:
            union_matrix = torch.max(union_matrix, tensor)
        return union_matrix

def load_K(adj,k):
    """
    快速求多个邻接矩阵的并集
    """
    adj_matrices = load_adjs_k(adj.fill_diagonal_(0), k=k)
    adj_matrices = adjacency_matrix_to_binary_tensor(adj_matrices[k-1])
    return adj_matrices.fill_diagonal_(1)

def filter_tensor(tensor, threshold):
    """
    复制并将张量中小于阈值的值置为0
    """
    filtered_tensor = tensor.clone()
    filtered_tensor[F.softmax(filtered_tensor) < threshold*F.softmax(filtered_tensor).max()] = 0
    return filtered_tensor

def filter_tensor_del(tensor, threshold):
    """
    复制并将张量中小于阈值的值置为0
    """
    filtered_tensor = tensor.clone()
    filtered_tensor[F.softmax(filtered_tensor) < threshold] = 0
    return filtered_tensor


def topk_common_indices(tensors, k):
    # 找到每个张量的前 k 个索引
    topk_indices = []
    for tensor in tensors:
        _, indices = torch.topk(tensor, k)
        topk_indices.append(set(indices.tolist()))

    # 找出所有集合的交集
    common_indices = set.intersection(*topk_indices)

    # 如果交集的大小大于 k，则返回前 k 个索引
    common_indices = list(common_indices)

    # 返回索引张量
    return torch.tensor(common_indices, dtype=torch.long)

def common_edges_adjacency_matrix(A, B):
    """
    求出A和修改后的B的共同边所构造的邻接矩阵C
    """
    att_adj = A * B
    adj = (att_adj > 0).float()
    adj[B > att_adj.max()] = 1.0
    adj.fill_diagonal_(1)
    # print(att_adj.max())
    # print(adj.max())
    # print(adj.sum()/(adj.shape[0]*adj.shape[0]))
    return adj

def compute_degrees(C):
    """
    求出C的度
    """
    return C.sum(dim=1)

def top_k_nodes_by_degree(degrees, k):
    """
    对度从大到小排序，求出前K个最大的度的节点索引
    """
    _, indices = torch.topk(degrees, k, largest=True)
    return indices

def modify_adj(adj, att, threshold, k):
    # 复制并过滤张量B
    filtered_B = filter_tensor(att, threshold)

    # 求出A和修改后的B的共同边构造的邻接矩阵C
    C = common_edges_adjacency_matrix(adj, filtered_B)

    # 计算C的度
    degrees = compute_degrees(C)

    # 获取前K个最大的度的节点索引
    top_k_indices = top_k_nodes_by_degree(degrees, k)

    return C, top_k_indices