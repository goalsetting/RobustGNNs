import torch

import utilstools
from utilstools.LoadSocialData import load_data_geometric
from utilstools.load_DBLP import load_DBLPdataset
from utilstools.utils2 import load_data3, sparse_mx_to_torch_sparse_tensor, load_adjs
#这个函数为自己编写的读取数据整合函数
def load_data(name,lr,device,gemic=False,UCI=False):
    if UCI:
        dataset=torch.load(f'./data/{name}.pth')
        features, labels, idx_train, idx_val, idx_test, idx_unlabel = utilstools.utils2.load_data_geometric(dataset.tensors[0],
                                                                                                            dataset.tensors[1],
                                                                                                            lr)
        return None,features.to(device), labels.to(device), idx_train, idx_val, idx_test, idx_unlabel
    else:
        if gemic:
            adj, data, labels, idx_train, idx_val, idx_test, idx_unlabel = load_data_geometric(name, lr)
            # adj = sparse_mx_to_torch_sparse_tensor(adj)
            return adj.to(device), data.to(device), labels.to(device), idx_train, idx_val, idx_test, idx_unlabel
        else:
            if name == 'DBLP':
                data, adj, labels, idx_train, idx_val, idx_test, idx_unlabel = load_DBLPdataset("./data/dblp.npz", lr)
                adj = sparse_mx_to_torch_sparse_tensor(adj)
                # data = normalize(data.astype(dtype=float))
                # data = sparse_mx_to_torch_sparse_tensor(data)
                return adj.to_dense().to(device), data.to(device), labels.to(device), idx_train, idx_val, idx_test, idx_unlabel
            else:
                if name == 'acm':
                    #  能不能设置成输出到文件，再从文件读的形式。
                    adj = load_adjs(path="./data/" + name, dataset=name)
                    adj = sparse_mx_to_torch_sparse_tensor(adj)

                    data, labels, idx_train, idx_val, idx_test, idx_unlabel = load_data3(path="./data/" + name + "/",
                                                                                             dataset=name,
                                                                                             lr=lr)
                    return adj.to_dense().to(device), data.to(device), labels.to(device), idx_train, idx_val, idx_test, idx_unlabel
                else:
                    adj = load_adjs(path="./data/", dataset=name)
                    adj = sparse_mx_to_torch_sparse_tensor(adj)
                    data, labels, idx_train, idx_val, idx_test, idx_unlabel = load_data3(path="./data/", dataset=name,
                                                                                         lr=lr)
                    return adj.to_dense().to(device), data.to(device), labels.to(device), idx_train, idx_val, idx_test, idx_unlabel