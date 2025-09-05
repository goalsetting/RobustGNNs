import networkx as nx
import numpy as np
import scipy as sp
from torch_geometric.utils import from_scipy_sparse_matrix, to_scipy_sparse_matrix
from scipy.sparse import identity
from utilstools.utils2 import normalize, normalize_adj


def adjtoedge(adj):
    # # 假设adj是一个稀疏邻接矩阵的 scipy.sparse.csr_matrix 类型
    # # 将稀疏矩阵转换为 COO 格式
    # adj_coo = adj.tocoo()
    #
    # # 构建 edge_index
    # edge_index = torch.tensor([adj_coo.row, adj_coo.col], dtype=torch.long)
    # 将 edge_index 转换为 torch_geometric 的数据结构
    edge_index, _ = from_scipy_sparse_matrix(adj)
    return edge_index


def edgetoadj(edge_index):
    # # 假设adj是一个稀疏邻接矩阵的 scipy.sparse.csr_matrix 类型
    # # 将稀疏矩阵转换为 COO 格式
    # adj_coo = adj.tocoo()
    #
    # # 构建 edge_index
    # edge_index = torch.tensor([adj_coo.row, adj_coo.col], dtype=torch.long)
    # 将 edge_index 转换为 torch_geometric 的数据结构
    adj_coo = to_scipy_sparse_matrix(edge_index)

    # 将 coo_matrix 转换为 csr_matrix
    adj = adj_coo.tocsr()
    # 获取图中节点的数量
    num_nodes = adj.shape[0]

    # 创建一个表示自环的稀疏矩阵，并将其权重设置为1
    self_loop = identity(num_nodes, format='csr')
    self_loop.data[:] = 1.0  # 将权重设置为1

    # 将自环添加到原始邻接矩阵上
    adj = adj + self_loop

    row_sum = np.array(adj.sum(1))
    row_inv_sqrt = np.power(row_sum, -0.5).flatten()
    row_inv_sqrt[np.isinf(row_inv_sqrt)] = 0.  # 处理可能出现的无穷值
    adj = adj.multiply(row_inv_sqrt[:, np.newaxis]).multiply(row_inv_sqrt[np.newaxis, :])

    return adj
