import math

from torch import nn
from torch.nn.modules.module import Module
import torch.nn.functional as F

import torch

from Robust_Utils import modify_adj, union_adjacency_matrices, topk_common_indices, load_K


class MLP(nn.Module):
    def __init__(self, nfeat, nhid, nclass, features, dropout):
        super(MLP, self).__init__()
        self.features = features
        self.linear1 = torch.nn.Linear(nfeat, nhid)
        self.linear2 = torch.nn.Linear(nhid, nclass)
        self.dropout = dropout

    def forward(self):
        x = self.features
        x = F.relu(self.linear1(x))
        x = F.dropout(x, self.dropout, training=self.training)
        x = self.linear2(x)
        return F.log_softmax(x, dim=1)

class GraphAttentionLayer(nn.Module):
    """
    Simple GAT layer, similar to https://arxiv.org/abs/1710.10903
    """
    def __init__(self, in_features, out_features, dropout, alpha, concat=True):
        super(GraphAttentionLayer, self).__init__()
        self.dropout = dropout
        self.in_features = in_features
        self.out_features = out_features
        self.alpha = alpha
        self.concat = concat

        self.W = nn.Parameter(torch.empty(size=(in_features, out_features)))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)
        self.a = nn.Parameter(torch.empty(size=(2*out_features, 1)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)

        self.leakyrelu = nn.LeakyReLU(self.alpha)

    def forward(self, h, adj):
        Wh = torch.mm(h, self.W) # h.shape: (N, in_features), Wh.shape: (N, out_features)
        e = self._prepare_attentional_mechanism_input(Wh)
        #我们需要进行一次掩码操作，即将邻接矩阵 ( A ) 中元素为 0 的位置，将其对应的注意力系数置为负无穷
        # 对注意力系数矩阵进行了稀疏化处理
        zero_vec = -9e15*torch.ones_like(e)
        attention = torch.where(adj > 0, e, zero_vec)
        #送入 softmax 函数中，就可以得到最终的注意力系数矩阵
        attention = F.softmax(attention, dim=1)

        attention = F.dropout(attention, self.dropout, training=self.training)

        h_prime = torch.matmul(attention, Wh)

        if self.concat:
            return F.elu(h_prime), attention
        else:
            return h_prime, attention

    def _prepare_attentional_mechanism_input(self, Wh):
        # Wh.shape (N, out_feature)
        # self.a.shape (2 * out_feature, 1)
        # Wh1&2.shape (N, 1)
        # e.shape (N, N)
        #将一个大小为  (2 * out_feature, 1) 的「注意力核」分解为两个大小为 ( out_feature, 1)  的「小核」，
        #一个用于自注意力，一个用于邻节点注意力。通过分别将这两个小核应用于节点
        #的特征 wh1 和节点 wh2 的特征  上，可以得到两个大小为   (N, 1)的张量。
        Wh1 = torch.matmul(Wh, self.a[:self.out_features, :])
        Wh2 = torch.matmul(Wh, self.a[self.out_features:, :])
        # broadcast add
        e = Wh1 + Wh2.T # N×1+1×N
        return self.leakyrelu(e)

    def __repr__(self):
        return self.__class__.__name__ + ' (' + str(self.in_features) + ' -> ' + str(self.out_features) + ')'

class Global_GraphAttentionLayer(nn.Module):
    """
    Simple GAT layer, similar to https://arxiv.org/abs/1710.10903
    """
    def __init__(self, in_features, out_features, dropout, alpha, concat=True):
        super(Global_GraphAttentionLayer, self).__init__()
        self.dropout = dropout
        self.in_features = in_features
        self.out_features = out_features
        self.alpha = alpha
        self.concat = concat

        self.W = nn.Parameter(torch.empty(size=(in_features, out_features)))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)
        self.a = nn.Parameter(torch.empty(size=(2*out_features, 1)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)

        self.leakyrelu = nn.LeakyReLU(self.alpha)

    def forward(self, h):
        Wh = torch.mm(h, self.W) # h.shape: (N, in_features), Wh.shape: (N, out_features)
        e = self._prepare_attentional_mechanism_input(Wh)

        attention = e
        #送入 softmax 函数中，就可以得到最终的注意力系数矩阵
        attention = F.softmax(attention, dim=1)

        attention = F.dropout(attention, self.dropout, training=self.training)

        h_prime = torch.matmul(attention, Wh)

        if self.concat:
            return F.elu(h_prime)
        else:
            return h_prime, attention

    def _prepare_attentional_mechanism_input(self, Wh):
        # Wh.shape (N, out_feature)
        # self.a.shape (2 * out_feature, 1)
        # Wh1&2.shape (N, 1)
        # e.shape (N, N)
        #将一个大小为  (2 * out_feature, 1) 的「注意力核」分解为两个大小为 ( out_feature, 1)  的「小核」，
        #一个用于自注意力，一个用于邻节点注意力。通过分别将这两个小核应用于节点
        #的特征 wh1 和节点 wh2 的特征  上，可以得到两个大小为   (N, 1)的张量。
        Wh1 = torch.matmul(Wh, self.a[:self.out_features, :])
        Wh2 = torch.matmul(Wh, self.a[self.out_features:, :])
        # broadcast add
        e = Wh1 + Wh2.T # N×1+1×N
        return self.leakyrelu(e)

    def __repr__(self):
        return self.__class__.__name__ + ' (' + str(self.in_features) + ' -> ' + str(self.out_features) + ')'

class Robust_layer(Module):
    def __init__(self, raw_infeatures, out_features, threshold=0.0, k=15, adj = []):
        super(Robust_layer, self).__init__()
        self.in_features = raw_infeatures
        self.out_features = out_features
        self.k = k
        self.order = 2
        self.adj = adj
        self.acc = 0
        self.maacc = 0
        self.union_adj = [union_adjacency_matrices(self.adj, i+1) for i in range(1,self.order)]
        self.modellayers = nn.Sequential()
        self.threshold = threshold
        self.warmup_num = 100
        self.P_gra_sel = 0.995
        self.dropout = 0.5
        nheads = 4
        self.attentions = [GraphAttentionLayer(out_features, out_features, dropout=0.5, alpha=0.2, concat=True) for _ in range(nheads)]
        self.attentions2 = [GraphAttentionLayer(out_features* nheads, out_features, dropout=0.5, alpha=0.2, concat=True) for _ in
                           range(nheads)]
        for i, attention in enumerate(self.attentions):
            self.add_module('attention_{}'.format(i), attention)
        for i, attention in enumerate(self.attentions2):
            self.add_module('attention2_{}'.format(i), attention)
        self.tau: float = 0.4

        self.fc1 = torch.nn.Linear(out_features, out_features)
        self.fc2 = torch.nn.Linear(out_features, out_features)

        self.fc11 = torch.nn.Linear(adj.shape[0], out_features)
        self.fc22 = torch.nn.Linear(out_features, out_features)

        self.in_att = nn.Linear(raw_infeatures, out_features)
        self.out_att = GraphAttentionLayer(out_features * nheads, out_features, dropout=0.5, alpha=0.2, concat=False)

    def Ncontrast(self, x_dis, adj_label, tau=1, train_index_sort=None):
        x_dis = torch.exp(tau * x_dis)
        x_dis_sum_mid = torch.sum(x_dis, 1)
        x_dis_sum_pos_mid = torch.sum(x_dis * adj_label, 1)
        x_dis_sum = x_dis_sum_mid[train_index_sort]
        x_dis_sum_pos = x_dis_sum_pos_mid[train_index_sort]
        loss = -torch.log(x_dis_sum_pos * (x_dis_sum ** (-1)) + 1e-8).mean()
        return loss
    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.W.size(1))
        self.W.data.uniform_(-stdv, stdv)

    def forward(self, features, update = False, epoch = 0):
        loss_gsi = 0
        loss_sim = 0
        loss = 0
        xs = []
        indicaces=[]
        features2 = self.in_att(features)

        norm_x = F.normalize(features2)
        cos_x = norm_x @ norm_x.t()
        # _, indices = torch.topk(cos_x.sum(1), k=self.k, largest=True)
        # max_va_pos = x.max(1)[0]
        # max_va_pos_index = max_va_pos >= self.PP
        # max_va_pos_index = max_va_pos >= 0
        # loss_gsi = self.Ncontrast(cos_x, self.adj, tau=1, train_index_sort=indices)

        _, indices = torch.topk(cos_x.sum(1), k=self.k, largest=True)
        # val_, pos_ = torch.topk(cos_x, int(cos_x.size(0) * (1 - self.P_gra_sel)), largest=False)
        # mask = cos_x < val_[:, -1].unsqueeze(1)
        # val_, pos_ = torch.topk(cos_x, int(cos_x.size(0) * (1 - self.P_gra_sel)), largest=True)
        # mask2 = cos_x > val_[:, -1].unsqueeze(1)
        # print(mask.sum())
        update = True
        if update:
            indices_change = []
            indices_change2 = []
            for i in range(len(self.union_adj)):
                # self.union_adj[i][mask] = 0

                adj = self.union_adj[i]
                # if i == len(self.union_adj):
                #     adj[mask] = 0
                #     adj[mask2] = 1
                # else:
                #     adj = self.union_adj[i]
                # adj[cos_x<]

                features2 = F.dropout(features2, self.dropout, training=self.training)

                x = torch.cat([att(features2, adj)[0] for att in self.attentions], dim=1)
                x = F.dropout(x, self.dropout, training=self.training)
                # x = torch.cat([att(x, adj)[0] for att in self.attentions2], dim=1)
                # x = F.dropout(x, self.dropout, training=self.training)
                x, att = self.out_att(x, adj)
                x = F.elu(x)
                loss_gsi += (cos_x[indices][:, indices] * att[indices][:, indices]).sum() / cos_x[indices][:,
                                                                                            indices].sum()
                # norm_x = F.normalize(x)
                # cos_x2 = norm_x @ norm_x.t()
                # loss_sim += self.loss_sim(cos_x,cos_x2)
                if epoch > self.warmup_num and epoch % 10 == 0:
                    ## update GRAPH
                    x_dis_mid = cos_x.detach().clone()
                    x_dis_mid1 = x_dis_mid * self.adj
                    val_, pos_ = torch.topk(x_dis_mid1, int(x_dis_mid.size(0) * (1 - self.P_gra_sel)))
                    indices_change.append(x_dis_mid1 > val_[:, -1].unsqueeze(1))

                    x_dis_mid2 = x_dis_mid * adj
                    val_, pos_ = torch.topk(x_dis_mid2, 5)
                    indices_change2.append(x_dis_mid2 > val_[:, -1].unsqueeze(1))
                xs.append(x)

            if epoch > self.warmup_num and epoch % 10 == 0:
                final_mask = None
                final_mask_add = None
                for i in range(len(indices_change)):
                    if final_mask is None:
                        final_mask = indices_change[i]
                        final_mask_add = indices_change2[i]
                        # print(final_mask.sum())
                    else:
                        final_mask *= indices_change[i]
                        final_mask_add *= indices_change2[i]
                        # print(final_mask.sum())
                print(final_mask.sum())
                self.adj = torch.where(final_mask, 1.0, 0.0)
                self.adj[final_mask_add] = 1.0
                self.union_adj = [union_adjacency_matrices(self.adj, i + 1) for i in range(1, self.order)]
                print("\n --> A new loop after graph update")
            for j in range(len(xs) - 1):
                for jj in range(j + 1, len(xs)):
                    loss += self.loss(xs[j][indices], xs[jj][indices])
        else:
            adj = self.adj

            features = features2
            features = F.dropout(features, self.dropout, training=self.training)
            x = torch.cat([att(features, adj)[0] for att in self.attentions], dim=1)
            # x = F.dropout(x, self.dropout, training=self.training)
            # x = torch.cat([att(x, adj)[0] for att in self.attentions2], dim=1)
            x, att = self.out_att(x, adj)
            x = F.elu(x)

        return x, 0.3*loss+0.7*loss_gsi/len(self.union_adj)
    def projection(self, z: torch.Tensor) -> torch.Tensor:
        z = F.elu(self.fc1(z))
        return self.fc2(z)

    def projection2(self, z: torch.Tensor) -> torch.Tensor:
        z = F.elu(self.fc11(z))
        return self.fc22(z)

    def sim(self, z1: torch.Tensor, z2: torch.Tensor):
        z1 = F.normalize(z1)
        z2 = F.normalize(z2)
        return torch.mm(z1, z2.t())

    def semi_loss(self, z1: torch.Tensor, z2: torch.Tensor):
        f = lambda x: torch.exp(x / self.tau)
        refl_sim = f(self.sim(z1, z1))
        between_sim = f(self.sim(z1, z2))

        return -torch.log(
            between_sim.diag()
            / (refl_sim.sum(1) + between_sim.sum(1) - refl_sim.diag()))
    def new_loss(self, z1, z2, adj):
        f = lambda x: torch.exp(x / self.tau)
        refl_sim = f(self.sim(z1, z1))
        between_sim = f(self.sim(z1, z2))
        # Create mask for positive samples
        pos_mask = (adj == 1)


        # Create mask for negative samples (inverse of positive samples)
        neg_mask = ~pos_mask

        # Extract positive and negative samples
        pos_sims_inter = refl_sim[pos_mask].flatten()
        pos_sims_intra = between_sim[pos_mask].flatten()
        # Calculate average similarity for positive and negative samples
        neg_sims_inter = refl_sim[neg_mask].flatten()
        neg_sims_intra = between_sim[neg_mask].flatten()
        return -torch.log(
            (pos_sims_inter.sum()+pos_sims_intra.sum())
            / (neg_sims_inter.sum() + neg_sims_intra.sum()))
    def batched_semi_loss(self, z1: torch.Tensor, z2: torch.Tensor,
                          batch_size: int):
        # Space complexity: O(BN) (semi_loss: O(N^2))
        device = z1.device
        num_nodes = z1.size(0)
        num_batches = (num_nodes - 1) // batch_size + 1
        f = lambda x: torch.exp(x / self.tau)
        indices = torch.arange(0, num_nodes).to(device)
        losses = []

        for i in range(num_batches):
            mask = indices[i * batch_size:(i + 1) * batch_size]
            refl_sim = f(self.sim(z1[mask], z1))  # [B, N]
            between_sim = f(self.sim(z1[mask], z2))  # [B, N]

            losses.append(-torch.log(
                between_sim[:, i * batch_size:(i + 1) * batch_size].diag()
                / (refl_sim.sum(1) + between_sim.sum(1)
                   - refl_sim[:, i * batch_size:(i + 1) * batch_size].diag())))

        return torch.cat(losses)

    def loss(self, z1: torch.Tensor, z2: torch.Tensor,
             mean: bool = True, batch_size: int = 0):
        h1 = self.projection(z1)
        h2 = self.projection(z2)
        # h1 = z1
        # h2 = z2

        if batch_size == 0:
            l1 = self.semi_loss(h1, h2)
            l2 = self.semi_loss(h2, h1)
        else:
            l1 = self.batched_semi_loss(h1, h2, batch_size)
            l2 = self.batched_semi_loss(h2, h1, batch_size)

        ret = (l1 + l2) * 0.5
        ret = ret.mean() if mean else ret.sum()

        return ret
    def loss_sim(self, z1: torch.Tensor, z2: torch.Tensor,adj,
             mean: bool = True, batch_size: int = 0):
        h1 = self.projection(z1)
        h2 = self.projection(z2)
        # h1 = z1
        # h2 = z2

        l1 = self.new_loss(h1, h2,adj)
        l2 = self.new_loss(h2, h1,adj)

        ret = (l1 + l2) * 0.5
        # ret = ret.mean() if mean else ret.sum()

        return ret
class Robust_new(Module):
    def __init__(self, raw_infeatures, out_features, threshold=0.0, k=15, adj=[]):
        super(Robust_new, self).__init__()
        self.in_features = raw_infeatures
        self.out_features = out_features
        self.k = k
        self.order = 5
        self.adj = adj
        self.acc = 0
        self.maacc = 0
        self.union_adj = [union_adjacency_matrices(self.adj, i+1) for i in range(1, self.order)]
        self.modellayers = nn.Sequential()
        self.threshold = threshold
        self.warmup_num = 300
        self.P_gra_sel = 0.995
        self.dropout = 0.5
        nheads = 4
        nlearn = self.order-1
        self.attentions = [GraphAttentionLayer(out_features, out_features, dropout=0.5, alpha=0.2, concat=True)
                           for _ in range(nheads)]
        for i, attention in enumerate(self.attentions):
            self.add_module('attention_{}'.format(i), attention)
        self.tau: float = 0.4

        self.fc1 = torch.nn.Linear(out_features, out_features)
        self.fc2 = torch.nn.Linear(out_features, out_features)

        self.in_atts = [nn.Linear(raw_infeatures, out_features)
                           for _ in range(nlearn)]


        for i, in_att in enumerate(self.in_atts):
            self.add_module('learn_{}'.format(i), in_att)
        self.out_att = GraphAttentionLayer(out_features * nheads, out_features, dropout=0.5, alpha=0.2,
                                           concat=False)

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.W.size(1))
        self.W.data.uniform_(-stdv, stdv)

    # 按照概率矩阵A采样边，构造两个增广图
    def sample_graph(self,A):
        # 生成一个与A相同大小的随机矩阵
        random_matrix = torch.rand_like(A)

        # 生成一个采样矩阵，当随机值小于对应的概率值时，保留边
        sampled_matrix = (random_matrix < A).float()

        return sampled_matrix

    def forward(self, features, update=False, epoch=0):
        loss_gsi = 0
        loss = 0
        xs = []
        indices_change = []
        indices_change2 = []
        features2 = [F.relu(in_att(features)) for in_att in self.in_atts]
        if update:
            for i in range(len(features2)):
                norm_x = F.normalize(features2[i])
                cos_x = norm_x @ norm_x.t()

                _, indices = torch.topk(cos_x.sum(1), k=self.k, largest=True)



                adj = self.union_adj[i]
                adj = adj*self.sample_graph(cos_x)
                # if epoch > self.warmup_num and epoch % 10 == 0:
                #     val_, pos_ = torch.topk(cos_x, int(cos_x.size(0) * (1 - self.P_gra_sel)), largest=False)
                #     mask = cos_x < val_[:, -1].unsqueeze(1)
                #     val_, pos_ = torch.topk(cos_x, int(cos_x.size(0) * (1 - self.P_gra_sel)), largest=True)
                #     mask2 = cos_x > val_[:, -1].unsqueeze(1)
                #     adj[mask] = 0
                #     adj[mask2] = 1

                x = F.dropout(features2[i], self.dropout, training=self.training)

                x = torch.cat([att(x, adj)[0] for att in self.attentions], dim=1)
                x = F.dropout(x, self.dropout, training=self.training)
                x, att = self.out_att(x, adj)
                x = F.elu(x)
                loss_gsi += (cos_x[indices][:, indices] * att[indices][:, indices]).sum() / cos_x[indices][:,
                                                                                            indices].sum()
                # norm_x = F.normalize(x)
                # cos_x2 = norm_x @ norm_x.t()
                # loss_sim += self.loss_sim(cos_x,cos_x2)
                if epoch > self.warmup_num and epoch % 10 == 0:
                    ## update GRAPH
                    x_dis_mid = cos_x.detach().clone()
                    x_dis_mid1 = x_dis_mid * self.adj
                    val_, pos_ = torch.topk(x_dis_mid1, int(x_dis_mid.size(0) * (1 - self.P_gra_sel)))
                    indices_change.append(x_dis_mid1 > val_[:, -1].unsqueeze(1))

                    x_dis_mid2 = x_dis_mid * adj
                    val_, pos_ = torch.topk(x_dis_mid2, 5)
                    indices_change2.append(x_dis_mid2 > val_[:, -1].unsqueeze(1))
                xs.append(x)
                if i == (len(features2)-1):
                    for j in range(len(xs) - 1):
                        for jj in range(j + 1, len(xs)):
                            loss += self.loss(xs[j][indices], xs[jj][indices])
                    if epoch > self.warmup_num and epoch % 10 == 0:
                        final_mask = None
                        final_mask_add = None
                        for i in range(len(indices_change)):
                            if final_mask is None:
                                final_mask = indices_change[i]
                                final_mask_add = indices_change2[i]
                                # print(final_mask.sum())
                            else:
                                final_mask *= indices_change[i]
                                final_mask_add *= indices_change2[i]
                                # print(final_mask.sum())
                        print(final_mask.sum())
                        print(final_mask_add.sum())
                        self.adj = torch.where(final_mask, 1.0, 0.0)
                        self.adj[final_mask_add] = 1.0
                        self.union_adj = [union_adjacency_matrices(self.adj, i+1) for i in range(1, self.order)]
                        print("\n --> A new loop after graph update")

        else:
            adj = self.adj
            xs = []
            for i in range(len(features2)):
                x = F.dropout(features2[i], self.dropout, training=self.training)
                x = torch.cat([att(x, adj)[0] for att in self.attentions], dim=1)
                # x = F.dropout(x, self.dropout, training=self.training)
                # x = torch.cat([att(x, adj)[0] for att in self.attentions2], dim=1)
                x, att = self.out_att(x, adj)
                x = F.elu(x)
                xs.append(x)

        # 使用torch.cat在特征维度上拼接这些张量
        # 特征维度是1，所以在dim=1上拼接
        x = torch.cat(xs, dim=1)
        return x, 0.3 * loss + 0.7 * loss_gsi / len(self.union_adj)

    def projection(self, z: torch.Tensor) -> torch.Tensor:
        z = F.elu(self.fc1(z))
        return self.fc2(z)

    def projection2(self, z: torch.Tensor) -> torch.Tensor:
        z = F.elu(self.fc11(z))
        return self.fc22(z)

    def sim(self, z1: torch.Tensor, z2: torch.Tensor):
        z1 = F.normalize(z1)
        z2 = F.normalize(z2)
        return torch.mm(z1, z2.t())

    def semi_loss(self, z1: torch.Tensor, z2: torch.Tensor):
        f = lambda x: torch.exp(x / self.tau)
        refl_sim = f(self.sim(z1, z1))
        between_sim = f(self.sim(z1, z2))

        return -torch.log(
            between_sim.diag()
            / (refl_sim.sum(1) + between_sim.sum(1) - refl_sim.diag()))
    def new_loss(self, z1, z2, adj):
        f = lambda x: torch.exp(x / self.tau)
        refl_sim = f(self.sim(z1, z1))
        between_sim = f(self.sim(z1, z2))
        # Create mask for positive samples
        pos_mask = (adj == 1)


        # Create mask for negative samples (inverse of positive samples)
        neg_mask = ~pos_mask

        # Extract positive and negative samples
        pos_sims_inter = refl_sim[pos_mask].flatten()
        pos_sims_intra = between_sim[pos_mask].flatten()
        # Calculate average similarity for positive and negative samples
        neg_sims_inter = refl_sim[neg_mask].flatten()
        neg_sims_intra = between_sim[neg_mask].flatten()
        return -torch.log(
            (pos_sims_inter.sum()+pos_sims_intra.sum())
            / (neg_sims_inter.sum() + neg_sims_intra.sum()))
    def batched_semi_loss(self, z1: torch.Tensor, z2: torch.Tensor,
                          batch_size: int):
        # Space complexity: O(BN) (semi_loss: O(N^2))
        device = z1.device
        num_nodes = z1.size(0)
        num_batches = (num_nodes - 1) // batch_size + 1
        f = lambda x: torch.exp(x / self.tau)
        indices = torch.arange(0, num_nodes).to(device)
        losses = []

        for i in range(num_batches):
            mask = indices[i * batch_size:(i + 1) * batch_size]
            refl_sim = f(self.sim(z1[mask], z1))  # [B, N]
            between_sim = f(self.sim(z1[mask], z2))  # [B, N]

            losses.append(-torch.log(
                between_sim[:, i * batch_size:(i + 1) * batch_size].diag()
                / (refl_sim.sum(1) + between_sim.sum(1)
                   - refl_sim[:, i * batch_size:(i + 1) * batch_size].diag())))

        return torch.cat(losses)

    def loss(self, z1: torch.Tensor, z2: torch.Tensor,
             mean: bool = True, batch_size: int = 0):
        h1 = self.projection(z1)
        h2 = self.projection(z2)
        # h1 = z1
        # h2 = z2

        if batch_size == 0:
            l1 = self.semi_loss(h1, h2)
            l2 = self.semi_loss(h2, h1)
        else:
            l1 = self.batched_semi_loss(h1, h2, batch_size)
            l2 = self.batched_semi_loss(h2, h1, batch_size)

        ret = (l1 + l2) * 0.5
        ret = ret.mean() if mean else ret.sum()

        return ret
    def loss_sim(self, z1: torch.Tensor, z2: torch.Tensor,adj,
             mean: bool = True, batch_size: int = 0):
        h1 = self.projection(z1)
        h2 = self.projection(z2)
        # h1 = z1
        # h2 = z2

        l1 = self.new_loss(h1, h2,adj)
        l2 = self.new_loss(h2, h1,adj)

        ret = (l1 + l2) * 0.5
        # ret = ret.mean() if mean else ret.sum()

        return ret
    def __repr__(self):
        return self.__class__.__name__ + ' (' \
               + str(self.in_features) + ' -> ' \
               + str(self.out_features) + ')'

class Robust_new2(Module):
    def __init__(self, raw_infeatures, out_features, threshold=0.0, k=15, adj=[]):
        super(Robust_new2, self).__init__()
        self.in_features = raw_infeatures
        self.out_features = out_features
        self.k = k
        self.order = 3
        self.adj = adj
        self.acc = 0
        self.maacc = 0
        self.union_adj = [union_adjacency_matrices(self.adj, i+1) for i in range(self.order-1, self.order)]
        self.modellayers = nn.Sequential()
        self.threshold = threshold
        self.warmup_num = 100
        self.P_gra_sel = 0.995
        self.dropout = 0.5
        nheads = 4
        self.attentions = [GraphAttentionLayer(out_features, out_features, dropout=0.5, alpha=0.2, concat=True)
                           for _ in range(nheads)]
        for i, attention in enumerate(self.attentions):
            self.add_module('attention_{}'.format(i), attention)
        self.tau: float = 0.4

        self.fc1 = torch.nn.Linear(out_features, out_features)
        self.fc2 = torch.nn.Linear(out_features, out_features)

        self.in_att = nn.Linear(raw_infeatures, out_features)

        self.out_att = GraphAttentionLayer(out_features * nheads, out_features, dropout=0.5, alpha=0.2,
                                           concat=False)

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.W.size(1))
        self.W.data.uniform_(-stdv, stdv)

    def forward(self, features, update=False, epoch=0):
        loss_gsi = 0
        loss = 0
        xs = []
        indices_change = []
        indices_change2 = []
        features2 = self.in_att(features)
        norm_x = F.normalize(features2)
        cos_x = norm_x @ norm_x.t()

        _, indices = torch.topk(cos_x.sum(1), k=self.k, largest=True)
        if update:
            for i in range(2):
                if i == 0:
                    adj = self.union_adj[i]
                else:
                    adj = self.adj

                x = F.dropout(features2, self.dropout, training=self.training)

                x = torch.cat([att(x, adj)[0] for att in self.attentions], dim=1)
                x = F.dropout(x, self.dropout, training=self.training)
                x, att = self.out_att(x, adj)
                x = F.elu(x)
                loss_gsi += (cos_x[indices][:, indices] * att[indices][:, indices]).sum() / cos_x[indices][:,
                                                                                            indices].sum()
                xs.append(x)

                if i == 0:
                    if epoch > self.warmup_num and epoch % 10 == 0:
                        ## update GRAPH
                        x_dis_mid = cos_x.detach().clone()
                        x_dis_mid1 = x_dis_mid * adj
                        val_, pos_ = torch.topk(x_dis_mid1, int(x_dis_mid.size(0) * (1 - self.P_gra_sel)))
                        indices_change.append(x_dis_mid1 > val_[:, -1].unsqueeze(1))
                        indices_change2.append(x_dis_mid1 > val_[:, -1].unsqueeze(1))
                        # x_dis_mid2 = att
                        # val_, pos_ = torch.topk(x_dis_mid2, 5)
                        # indices_change2.append(x_dis_mid2 > val_[:, -1].unsqueeze(1))

                    if epoch > self.warmup_num and epoch % 10 == 0:
                        final_mask = None
                        final_mask_add = None
                        for i in range(len(indices_change)):
                            if final_mask is None:
                                final_mask = indices_change[i]
                                final_mask_add = indices_change2[i]
                                # print(final_mask.sum())
                            else:
                                final_mask *= indices_change[i]
                                final_mask_add *= indices_change2[i]
                                # print(final_mask.sum())
                        print(final_mask.sum())
                        print(final_mask_add.sum())
                        self.adj = torch.where(final_mask, 1.0, 0.0)
                        self.adj[final_mask_add] = 1.0
                        self.union_adj = [union_adjacency_matrices(self.adj, i+1) for i in range(self.order-1, self.order)]
                        print("\n --> A new loop after graph update")
            if i == (len(features2)-1):
                for j in range(len(xs) - 1):
                    for jj in range(j + 1, len(xs)):
                        loss += self.loss(xs[j][indices], xs[jj][indices])
        else:
            adj = self.adj
            x = F.dropout(features2, self.dropout, training=self.training)
            x = torch.cat([att(x, adj)[0] for att in self.attentions], dim=1)
            x = F.dropout(x, self.dropout, training=self.training)
            # x = torch.cat([att(x, adj)[0] for att in self.attentions2], dim=1)
            x, att = self.out_att(x, adj)
            x = F.elu(x)

        return x, 0.3 * loss + 0.7 * loss_gsi / len(self.union_adj)

    def projection(self, z: torch.Tensor) -> torch.Tensor:
        z = F.elu(self.fc1(z))
        return self.fc2(z)

    def projection2(self, z: torch.Tensor) -> torch.Tensor:
        z = F.elu(self.fc11(z))
        return self.fc22(z)

    def sim(self, z1: torch.Tensor, z2: torch.Tensor):
        z1 = F.normalize(z1)
        z2 = F.normalize(z2)
        return torch.mm(z1, z2.t())

    def semi_loss(self, z1: torch.Tensor, z2: torch.Tensor):
        f = lambda x: torch.exp(x / self.tau)
        refl_sim = f(self.sim(z1, z1))
        between_sim = f(self.sim(z1, z2))

        return -torch.log(
            between_sim.diag()
            / (refl_sim.sum(1) + between_sim.sum(1) - refl_sim.diag()))
    def new_loss(self, z1, z2, adj):
        f = lambda x: torch.exp(x / self.tau)
        refl_sim = f(self.sim(z1, z1))
        between_sim = f(self.sim(z1, z2))
        # Create mask for positive samples
        pos_mask = (adj == 1)


        # Create mask for negative samples (inverse of positive samples)
        neg_mask = ~pos_mask

        # Extract positive and negative samples
        pos_sims_inter = refl_sim[pos_mask].flatten()
        pos_sims_intra = between_sim[pos_mask].flatten()
        # Calculate average similarity for positive and negative samples
        neg_sims_inter = refl_sim[neg_mask].flatten()
        neg_sims_intra = between_sim[neg_mask].flatten()
        return -torch.log(
            (pos_sims_inter.sum()+pos_sims_intra.sum())
            / (neg_sims_inter.sum() + neg_sims_intra.sum()))
    def batched_semi_loss(self, z1: torch.Tensor, z2: torch.Tensor,
                          batch_size: int):
        # Space complexity: O(BN) (semi_loss: O(N^2))
        device = z1.device
        num_nodes = z1.size(0)
        num_batches = (num_nodes - 1) // batch_size + 1
        f = lambda x: torch.exp(x / self.tau)
        indices = torch.arange(0, num_nodes).to(device)
        losses = []

        for i in range(num_batches):
            mask = indices[i * batch_size:(i + 1) * batch_size]
            refl_sim = f(self.sim(z1[mask], z1))  # [B, N]
            between_sim = f(self.sim(z1[mask], z2))  # [B, N]

            losses.append(-torch.log(
                between_sim[:, i * batch_size:(i + 1) * batch_size].diag()
                / (refl_sim.sum(1) + between_sim.sum(1)
                   - refl_sim[:, i * batch_size:(i + 1) * batch_size].diag())))

        return torch.cat(losses)

    def loss(self, z1: torch.Tensor, z2: torch.Tensor,
             mean: bool = True, batch_size: int = 0):
        h1 = self.projection(z1)
        h2 = self.projection(z2)
        # h1 = z1
        # h2 = z2

        if batch_size == 0:
            l1 = self.semi_loss(h1, h2)
            l2 = self.semi_loss(h2, h1)
        else:
            l1 = self.batched_semi_loss(h1, h2, batch_size)
            l2 = self.batched_semi_loss(h2, h1, batch_size)

        ret = (l1 + l2) * 0.5
        ret = ret.mean() if mean else ret.sum()

        return ret
    def loss_sim(self, z1: torch.Tensor, z2: torch.Tensor,adj,
             mean: bool = True, batch_size: int = 0):
        h1 = self.projection(z1)
        h2 = self.projection(z2)
        # h1 = z1
        # h2 = z2

        l1 = self.new_loss(h1, h2,adj)
        l2 = self.new_loss(h2, h1,adj)

        ret = (l1 + l2) * 0.5
        # ret = ret.mean() if mean else ret.sum()

        return ret
    def __repr__(self):
        return self.__class__.__name__ + ' (' \
               + str(self.in_features) + ' -> ' \
               + str(self.out_features) + ')'