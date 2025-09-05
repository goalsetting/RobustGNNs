
import os.path as osp
import numpy as np
import scipy as sp
from torch_geometric.utils import from_scipy_sparse_matrix, to_scipy_sparse_matrix
from scipy.sparse import identity
import numpy
import torch
from torch_geometric.datasets import Reddit

import utilstools
from utilstools.dataset import get_dataset
import scipy.sparse as sp

##这个函数为torch_geometric库数据的读取函数，以及数据类型的转换
from utilstools.utils2 import load_data_geometric, normalize_adj


def adjacency_matrix_to_edge_index(adj):
    # # 假设adj是一个稀疏邻接矩阵的 scipy.sparse.csr_matrix 类型
    # # 将稀疏矩阵转换为 COO 格式
    # adj_coo = adj.tocoo()
    #
    # # 构建 edge_index
    # edge_index = torch.tensor([adj_coo.row, adj_coo.col], dtype=torch.long)
    # 将 edge_index 转换为 torch_geometric 的数据结构
    edge_index, _ = from_scipy_sparse_matrix(adj)
    return edge_index


def edge_index_to_adjacency_matrix2(edge_index):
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

    return adj.todense()

# def adjacency_matrix_to_edge_index(adjacency_matrix):
#     edge_index = []
#     num_nodes = adjacency_matrix.shape[0]
#
#     for i in range(num_nodes):
#         for j in range(num_nodes):
#             if adjacency_matrix[i][j] != 0:
#                 edge_index.append([i, j])
#
#     # Transpose the edge list for PyTorch Geometric convention
#     edge_index = torch.tensor(edge_index).t().contiguous()
#
#     return edge_index
#
def edge_index_to_adjacency_matrix(edge_index, num_nodes):
    adjacency_matrix = numpy.zeros((num_nodes, num_nodes))

    # Assuming edge_index is a tensor of shape (2, num_edges)
    # where each column represents an edge (source node, target node)
    for src, tgt in edge_index.t():
        adjacency_matrix[src][tgt] = 1
        adjacency_matrix[tgt][src] = 1  # Uncomment for undirected graph
    adj = sp.csr_matrix(adjacency_matrix)
    adj = normalize_adj(adj + sp.eye(adj.shape[0]))
    return torch.FloatTensor(adj.tocsr().todense())

def load_data_geometric(name,lr):
    #12个数据集，建议学习一下torch_geometric库函数的使用定义图卷积层，这样可以不用数据预处理。FutherGroup.py有个例子
    #'Cora', 'CiteSeer', 'PubMed', 'DBLP', 'Karate', 'WikiCS', 'Coauthor-CS', 'Coauthor-Phy','Amazon-Computers', 'Amazon-Photo', 'ogbn-arxiv', 'ogbg-code'
    if name == 'Reddit':
        path = osp.join("../data", name)
        dataset = Reddit(path)
    else:
        path = osp.expanduser(f'./datasets')
        path = osp.join(path, name)
        dataset = get_dataset(path, name)

    #转化为临界矩阵的格式
    adj = edge_index_to_adjacency_matrix(dataset.edge_index,dataset.x.shape[0])

    features, labels, idx_train, idx_val, idx_test, idx_unlabel=utilstools.utils2.load_data_geometric(dataset.x, dataset.y, lr)
    # idx_train = dataset.train_mask
    # idx_test = dataset.test_mask
    return adj, features, labels, idx_train, idx_val, idx_test, idx_unlabel
#标签率的设置参考原始的loaddata代码

# load_data_geometric("Amazon-Photo",5)