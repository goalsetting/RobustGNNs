import math

from torch import nn
from torch.nn import Parameter
from torch.nn.modules.module import Module
import torch.nn.functional as F

import torch

from Robust_Utils import union_adjacency_matrices

class GraphConvolution(Module):
    def __init__(self, in_features, out_features, bias=True):
        super(GraphConvolution, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, input, adj):
        support = torch.mm(input, self.weight)
        output = torch.spmm(adj, support)
        if self.bias is not None:
            return output + self.bias
        else:
            return output

    def __repr__(self):
        return self.__class__.__name__ + ' (' \
               + str(self.in_features) + ' -> ' \
               + str(self.out_features) + ')'


class SpecialSpmmFunction(torch.autograd.Function):
    """Special function for only sparse region backpropataion layer."""

    @staticmethod
    def forward(ctx, indices, values, shape, b):
        assert indices.requires_grad == False
        a = torch.sparse_coo_tensor(indices, values, shape)
        ctx.save_for_backward(a, b)
        ctx.N = shape[0]
        return torch.matmul(a, b)

    @staticmethod
    def backward(ctx, grad_output):
        a, b = ctx.saved_tensors
        grad_values = grad_b = None
        if ctx.needs_input_grad[1]:
            grad_a_dense = grad_output.matmul(b.t())
            edge_idx = a._indices()[0, :] * ctx.N + a._indices()[1, :]
            grad_values = grad_a_dense.view(-1)[edge_idx]
        if ctx.needs_input_grad[3]:
            grad_b = a.t().matmul(grad_output)
        return None, grad_values, None, grad_b


class SpecialSpmm(nn.Module):
    def forward(self, indices, values, shape, b):
        return SpecialSpmmFunction.apply(indices, values, shape, b)


class GraphAttentionLayer(nn.Module):
    def __init__(self, in_dim, out_dim, dropout, alpha, concat=True):
        super(GraphAttentionLayer, self).__init__()
        self.alpha = alpha
        self.concat = concat

        self.W = nn.Parameter(torch.zeros(size=(in_dim, out_dim)), requires_grad=True)
        nn.init.xavier_normal_(self.W.data, gain=1.414)

        self.a = nn.Parameter(torch.zeros(size=(1, 2 * out_dim)), requires_grad=True)
        nn.init.xavier_normal_(self.a.data, gain=1.414)

        self.dropout = nn.Dropout(dropout)
        self.leakyrelu = nn.LeakyReLU(self.alpha)
        self.special_spmm = SpecialSpmm()

    def forward(self, input, adj):
        dv = 'cuda' if input.is_cuda else 'cpu'
        N = input.size()[0]  # 节点数量2708
        edge_index = adj.nonzero().t()

        # 先对所有特征进行一次线性变换
        input = torch.mm(input,self.W)

        # 连接节点与其所有邻居的表示
        hidden = torch.cat((input[edge_index[0, :], :], input[edge_index[1, :], :]), dim=1).t()

        # 通过向量a得到分数
        edge_value = torch.exp(-self.leakyrelu(self.a.mm(hidden).squeeze()))  # 注意力中的分子
        e_rowsum = self.special_spmm(edge_index, edge_value, torch.Size([N, N]), torch.ones(size=(N, 1), device=dv))

        edge_value = self.dropout(edge_value)

        # 这也是一个技巧，乘完特征再去除，跟算完注意力再去乘特征是一个道理
        h_prime = self.special_spmm(edge_index, edge_value, torch.Size([N, N]), input)
        h_prime = h_prime.div(e_rowsum)
        if self.concat:
            return F.elu(h_prime)
        else:
            return h_prime


class EfficientAttention(nn.Module):

    def __init__(self, in_channels, key_channels, head_count, value_channels):
        super().__init__()
        self.in_channels = in_channels
        self.key_channels = key_channels
        self.head_count = head_count
        self.value_channels = value_channels

        self.keys = nn.Linear(in_channels, key_channels)
        self.queries = nn.Linear(in_channels, key_channels)
        self.values = nn.Linear(in_channels, value_channels)
        self.reprojection = nn.Linear(key_channels, key_channels)

    def forward(self, input_):
        keys = self.keys(input_)
        queries = self.queries(input_)
        values = self.values(input_)
        head_key_channels = self.key_channels // self.head_count
        head_value_channels = self.value_channels // self.head_count

        attended_values = []
        for i in range(self.head_count):
            key = F.softmax(keys[:,i * head_key_channels: (i + 1) * head_key_channels], dim=0)
            query = F.softmax(queries[:,i * head_key_channels: (i + 1) * head_key_channels], dim=1)
            value = values[:,i * head_value_channels: (i + 1) * head_value_channels]
            context = key.transpose(0, 1) @ value
            attended_value = query @context
            attended_values.append(attended_value)

        aggregated_values = torch.cat(attended_values, dim=1)
        attention = self.reprojection(aggregated_values)
        return attention

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff=2048, dropout=0.1):
        super().__init__()

        # We set d_ff as a default to 2048
        self.linear_1 = nn.Linear(d_model, d_ff)
        self.dropout = nn.Dropout(dropout)
        self.linear_2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        x = self.dropout(F.relu(self.linear_1(x)))
        x = self.linear_2(x)
        return x

class EncoderLayer(nn.Module):
    def __init__(self, d_model, heads, dropout=0.1):
        super().__init__()
        self.norm_1 = Norm(d_model)
        self.norm_2 = Norm(d_model)
        self.effectattn = EfficientAttention(in_channels = d_model, key_channels =d_model, head_count =heads, value_channels = d_model)
        self.ff = FeedForward(d_model, dropout=dropout)
        self.dropout_1 = nn.Dropout(dropout)
        self.dropout_2 = nn.Dropout(dropout)

    def forward(self, x):
        x2 = F.normalize(x)
        x_pre = self.effectattn(x2)
        x = x + self.dropout_1(x_pre)
        x2 = F.normalize(x)
        x = x + self.dropout_2(self.ff(x2))
        return x

class Norm(nn.Module):
    def __init__(self, d_model, eps=1e-6):
        super().__init__()

        self.size = d_model

        # create two learnable parameters to calibrate normalisation
        self.alpha = nn.Parameter(torch.ones(self.size))
        self.bias = nn.Parameter(torch.zeros(self.size))

        self.eps = eps

    def forward(self, x):
        norm = self.alpha * (x - x.mean(dim=-1, keepdim=True)) \
               / (x.std(dim=-1, keepdim=True) + self.eps) + self.bias
        return norm

class GraphAttentionLayer_raw(nn.Module):
    """
    Simple GAT layer, similar to https://arxiv.org/abs/1710.10903
    """
    def __init__(self, in_features, out_features, dropout, alpha, concat=True):
        super(GraphAttentionLayer_raw, self).__init__()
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

#原版本
class Robust_final7(Module):
    def __init__(self, raw_infeatures, out_features, threshold=0.0, k=15, adj=[]):
        super(Robust_final7, self).__init__()
        self.in_features = raw_infeatures
        self.out_features = out_features
        self.k = k

        self.p1 = 0.85
        self.p2 = 0.7
        self.p3 = 0.85
        self.tha = 0.85
        self.order = 2
        self.adj = adj
        self.adj_c = adj.clone().detach()
        self.union_adj = [union_adjacency_matrices(self.adj.clone(), i + 1) for i in range(1, self.order)]
        self.acc = 0
        self.maacc = 0

        self.modellayers = nn.Sequential()
        self.threshold = threshold

        self.dropout = 0.5
        self.tau: float = 0.3

        self.nheads = 4

        self.attentions = [GraphAttentionLayer(out_features, out_features, dropout=0.5, alpha=0.2, concat=True)
                           for _ in range(self.nheads)]

        self.attentions2 = [GraphAttentionLayer(out_features, out_features, dropout=0.5, alpha=0.2, concat=True)
                           for _ in range(self.nheads)]


        for i, attention in enumerate(self.attentions):
            self.add_module('attention_{}'.format(i), attention)

        for i, attention2 in enumerate(self.attentions2):
            self.add_module('attention2_{}'.format(i), attention2)

        self.fc1 = torch.nn.Linear(out_features, out_features)
        self.fc2 = torch.nn.Linear(out_features, out_features)

        self.in_att = nn.Linear(raw_infeatures, out_features)
        self.o_att = GraphAttentionLayer_raw(out_features * self.nheads, out_features, dropout=0.5, alpha=0.2,
                                               concat=True)

        self.gloabal_layers = EncoderLayer(out_features, 4, 0.5)
    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.W.size(1))
        self.W.data.uniform_(-stdv, stdv)
    def forward(self, features, update=False, epoch=0):
        loss = 0
        xs = []
        loss_gsi = 0
        T_x = features
        T_x = F.elu(self.in_att(T_x))
        norm_x = F.normalize(T_x)
        cos_x = (norm_x @ norm_x.t())
        # T_x = torch.mm(F.softmax(cos_x),T_x)
        T_x = F.elu(self.gloabal_layers(T_x))

        temp = self.adj.clone().detach()
        mask = self.adj.sum(1) > 0
        adj = self.adj
        if epoch > 0 and epoch % 5 == 0:
            self.adj = torch.where(cos_x.float() > self.p1,
                                   torch.tensor(1.0, dtype=cos_x.float().dtype).to(cos_x.device), self.adj_c.float())
            temp[cos_x <= self.p1] = 0.0
            # print("对比的邻居个数："+str(temp.sum()))
            self.adj[(cos_x * adj) < self.p2] = 0.0
            # print("删除邻居的个数："+str(((cos_x * adj) < self.p2).sum()))
            self.union_adj = [union_adjacency_matrices(self.adj.clone(), i + 1) for i in range(1, self.order)]
            self.union_adj[0][(cos_x * self.union_adj[0]) < self.p2] = 0.0

            mask = ((cos_x * self.adj).sum(dim=1) / ((cos_x * self.adj) > 0).sum(dim=1)) > self.p3
        adj = self.adj
        for i in range(len(self.attentions)):
            x = T_x
            x = F.dropout(x, self.dropout, training=self.training)
            x = self.attentions[i](x, adj)
            x = F.dropout(x, self.dropout, training=self.training)
            x = self.attentions2[i](x, adj)
            xs.append(x)

        x = torch.cat(xs, dim=1)
        x = F.dropout(x, self.dropout, training=self.training)
        x, a = self.o_att(x,adj)

        loss_gsi += (cos_x * a).sum() / cos_x.sum()
        # print("链路预测准确率："+str(accuracy))
        for j in range(len(xs) - 1):
            for jj in range(j + 1, len(xs)):
                loss += self.loss(xs[j][mask], xs[jj][mask], self.adj[mask][:,mask])
        return x, 0.3 * loss + 0.7 * loss_gsi
    def projection(self, z: torch.Tensor) -> torch.Tensor:
        z = F.elu(self.fc1(z))
        return self.fc2(z)

    def sim(self, z1: torch.Tensor, z2: torch.Tensor):
        z1 = F.normalize(z1)
        z2 = F.normalize(z2)
        return torch.mm(z1, z2.t())
    def nei_con_loss(self,z1: torch.Tensor, z2: torch.Tensor, adj, hidden_norm: bool = True):
        '''neighbor contrastive loss'''
        adj = adj - torch.diag_embed(adj.diag())  # remove self-loop
        adj[adj > 0] = 1
        nei_count = torch.sum(adj, 1) * 2 + 1  # intra-view nei+inter-view nei+self inter-view
        nei_count = torch.squeeze(torch.tensor(nei_count))

        f = lambda x: torch.exp(x / self.tau)
        intra_view_sim = f(self.sim(z1, z1))
        inter_view_sim = f(self.sim(z1, z2))

        loss = (inter_view_sim.diag() + (intra_view_sim.mul(adj)).sum(1) + (inter_view_sim.mul(adj)).sum(1)) / (
                intra_view_sim.sum(1) + inter_view_sim.sum(1) - intra_view_sim.diag())
        loss = loss / nei_count  # divided by the number of positive pairs for each node

        return -torch.log(loss)
    def loss(self, z1: torch.Tensor, z2: torch.Tensor,adj,
             mean: bool = True, batch_size: int = 0):
        h1 = self.projection(z1)
        h2 = self.projection(z2)
        # h1 = z1
        # h2 = z2

        if batch_size == 0:
            l1 = self.nei_con_loss(h1, h2, adj)
            l2 = self.nei_con_loss(h2, h1, adj)

        ret = (l1 + l2) * 0.5
        ret = ret.mean() if mean else ret.sum()

        return ret

#原版本
class Robust_final6(Module):
    def __init__(self, raw_infeatures, out_features, threshold=0.0, k=15, adj=[]):
        super(Robust_final6, self).__init__()
        self.in_features = raw_infeatures
        self.out_features = out_features
        self.k = k

        self.p1 = 0.8
        self.p2 = 0.1
        self.p3 = 0.8
        self.tha = 0.75
        self.order = 2
        self.adj = adj
        self.adj_c = adj.clone().detach()
        self.union_adj = [union_adjacency_matrices(self.adj.clone(), i + 1) for i in range(1, self.order)]
        self.acc = 0
        self.maacc = 0

        self.modellayers = nn.Sequential()
        self.threshold = threshold

        self.dropout = 0.45
        self.tau: float = 0.2

        self.nheads = 4

        self.attentions = [GraphAttentionLayer(out_features, out_features, dropout=0.5, alpha=0.2, concat=True)
                           for _ in range(self.nheads)]
        self.attentions2 = GraphAttentionLayer(out_features*self.nheads, out_features, dropout=0.5, alpha=0.2, concat=True)


        for i, attention in enumerate(self.attentions):
            self.add_module('attention_{}'.format(i), attention)


        self.gc = GraphConvolution(out_features, out_features)
        self.gc2 = GraphConvolution(out_features, out_features)

        self.fc1 = torch.nn.Linear(out_features, out_features)
        self.fc2 = torch.nn.Linear(out_features, out_features)

        self.in_att = nn.Linear(raw_infeatures, out_features)
        self.o_att = nn.Linear(out_features*self.order, 128)

        self.gloabal_layers = EncoderLayer(out_features, 4, 0.5)
    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.W.size(1))
        self.W.data.uniform_(-stdv, stdv)
    def forward(self, features, update=False, epoch=0):
        loss = 0
        xs = []
        loss_gsi = 0
        T_x = features
        T_x = F.elu(self.in_att(T_x))
        norm_x = F.normalize(T_x)
        cos_x = (norm_x @ norm_x.t())
        # T_x = torch.mm(F.softmax(cos_x),T_x)
        T_x = F.elu(self.gloabal_layers(T_x))


        temp = self.adj.clone().detach()
        mask = self.adj.sum(1) > 0

        for i in range(len(self.union_adj)+1):
            if i >= 0:
                adj = self.adj
                if epoch > 1000 and epoch % 5 == 0:
                    self.adj = torch.where(cos_x.float() > self.p1, torch.tensor(1.0, dtype=cos_x.float().dtype).to(cos_x.device), self.adj_c.float())
                    temp[cos_x <= self.p1] = 0.0
                    # print("对比的邻居个数："+str(temp.sum()))
                    self.adj[(cos_x * adj) < self.p2] = 0.0
                    # print("删除邻居的个数："+str(((cos_x * adj) < self.p2).sum()))
                    self.union_adj = [union_adjacency_matrices(self.adj.clone(), i + 1) for i in range(1, self.order)]
                    self.union_adj[0][(cos_x * self.union_adj[0]) < self.p2] = 0.0

                    mask = ((cos_x * self.adj).sum(dim=1) / ((cos_x * self.adj) > 0).sum(dim=1)) > self.p3
                    # print('select:' + str(mask.sum()))
            else:
                adj = self.union_adj[i-1]
            x = T_x
            x = F.dropout(x, self.dropout, training=self.training)
            x = torch.cat([att(x, adj) for att in self.attentions], dim=1)
            x = F.dropout(x, self.dropout, training=self.training)
            x = self.attentions2(x, adj)
            xs.append(x)
            # x = self.gc(x, adj)
            # x = F.dropout(x, self.dropout, training=self.training)
            # x = self.gc2(x, adj)

        x = torch.cat(xs, dim=1)
        x = F.dropout(x, self.dropout, training=self.training)
        x = self.o_att(x)
        norm_x = F.normalize(x)
        a = norm_x @ norm_x.t() * self.adj
        # loss_gsi2 += (cos_x * a).sum() / cos_x.sum()

        b = cos_x * self.adj
        a = (a > self.tha).float()
        accuracy = (a.view(-1) == self.adj_c.view(-1)).float().mean()
        a = a[mask][:,mask]
        b = (b > self.tha).float()[mask][:,mask]
        loss_gsi += F.binary_cross_entropy(a.view(-1), b.view(-1))

        # print("链路预测准确率："+str(accuracy))
        for j in range(len(xs) - 1):
            for jj in range(j + 1, len(xs)):
                loss += self.loss(xs[j][mask], xs[jj][mask], self.adj[mask][:,mask])
        return x, 0.3 * loss + 0.7 * loss_gsi
    def projection(self, z: torch.Tensor) -> torch.Tensor:
        z = F.elu(self.fc1(z))
        return self.fc2(z)

    def sim(self, z1: torch.Tensor, z2: torch.Tensor):
        z1 = F.normalize(z1)
        z2 = F.normalize(z2)
        return torch.mm(z1, z2.t())
    def nei_con_loss(self,z1: torch.Tensor, z2: torch.Tensor, adj, hidden_norm: bool = True):
        '''neighbor contrastive loss'''
        adj = adj - torch.diag_embed(adj.diag())  # remove self-loop
        adj[adj > 0] = 1
        nei_count = torch.sum(adj, 1) * 2 + 1  # intra-view nei+inter-view nei+self inter-view
        nei_count = torch.squeeze(torch.tensor(nei_count))

        f = lambda x: torch.exp(x / self.tau)
        intra_view_sim = f(self.sim(z1, z1))
        inter_view_sim = f(self.sim(z1, z2))

        loss = (inter_view_sim.diag() + (intra_view_sim.mul(adj)).sum(1) + (inter_view_sim.mul(adj)).sum(1)) / (
                intra_view_sim.sum(1) + inter_view_sim.sum(1) - intra_view_sim.diag())
        loss = loss / nei_count  # divided by the number of positive pairs for each node

        return -torch.log(loss)
    def loss(self, z1: torch.Tensor, z2: torch.Tensor,adj,
             mean: bool = True, batch_size: int = 0):
        h1 = self.projection(z1)
        h2 = self.projection(z2)
        # h1 = z1
        # h2 = z2

        if batch_size == 0:
            l1 = self.nei_con_loss(h1, h2, adj)
            l2 = self.nei_con_loss(h2, h1, adj)

        ret = (l1 + l2) * 0.5
        ret = ret.mean() if mean else ret.sum()

        return ret

#原版本
class Robust_final5(Module):
    def __init__(self, raw_infeatures, out_features, threshold=0.0, k=15, adj=[]):
        super(Robust_final5, self).__init__()
        self.in_features = raw_infeatures
        self.out_features = out_features
        self.k = k
        #[0.8,0.8,0.7,0.8]
        self.p1 = 0.85
        self.p2 = 0.85
        self.p3 = 0.7
        self.tha = 0.85
        self.order = 3
        self.adj = adj
        self.adj_c = adj.clone().detach()
        self.union_adj = [union_adjacency_matrices(self.adj.clone(), i + 1) for i in range(1, self.order)]
        self.acc = 0
        self.maacc = 0

        self.modellayers = nn.Sequential()
        self.threshold = threshold

        self.dropout = 0.5
        self.tau: float = 0.3

        self.nheads = 4

        self.attentions = [GraphAttentionLayer(out_features, out_features, dropout=0.5, alpha=0.2, concat=True)
                           for _ in range(self.nheads)]
        self.attentions2 = GraphAttentionLayer(out_features*self.nheads, out_features, dropout=0.5, alpha=0.2, concat=True)


        for i, attention in enumerate(self.attentions):
            self.add_module('attention_{}'.format(i), attention)


        self.gc = GraphConvolution(out_features, out_features)
        self.gc2 = GraphConvolution(out_features, out_features)

        self.fc1 = torch.nn.Linear(out_features, out_features)
        self.fc2 = torch.nn.Linear(out_features, out_features)

        self.in_att = nn.Linear(raw_infeatures, out_features)
        self.o_att = nn.Linear(out_features*self.order, out_features)


    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.W.size(1))
        self.W.data.uniform_(-stdv, stdv)
    def forward(self, features, update=False, epoch=0):
        loss = 0
        xs = []
        loss_gsi2 = 0
        T_x = features
        T_x = F.elu(self.in_att(T_x))
        norm_x = F.normalize(T_x)
        cos_x = (norm_x @ norm_x.t())

        temp = self.adj.clone().detach()
        mask = self.adj.sum(1) > 0

        for i in range(len(self.union_adj)+1):
            if i >= 0:
                adj = self.adj
                if epoch > 0 and epoch % 5 == 0:
                    self.adj = torch.where(cos_x.float() > self.p1, torch.tensor(1.0, dtype=cos_x.float().dtype).to(cos_x.device), self.adj_c.float())
                    temp[cos_x <= self.p1] = 0.0
                    # print("对比的邻居个数："+str(temp.sum()))
                    self.adj[(cos_x * adj) < self.p2] = 0.0
                    # print("删除邻居的个数："+str(((cos_x * adj) < self.p2).sum()))
                    self.union_adj = [union_adjacency_matrices(self.adj.clone(), i + 1) for i in range(1, self.order)]
                    for jj in range(len(self.union_adj)):
                        self.union_adj[jj][(cos_x * self.union_adj[jj]) < self.p2] = 0.0

                    mask = ((cos_x * self.adj).sum(dim=1) / ((cos_x * self.adj) > 0).sum(dim=1)) > self.p3
                    # print('select:' + str(mask.sum()))
            else:
                adj = self.union_adj[i-1]
            x = T_x
            x = torch.cat([att(x, adj) for att in self.attentions], dim=1)
            x = F.dropout(x, self.dropout, training=self.training)
            x = self.attentions2(x, adj)
            xs.append(x)
            # x = self.gc(x, adj)
            # x = F.dropout(x, self.dropout, training=self.training)
            # x = self.gc2(x, adj)

        x = torch.cat(xs, dim=1)
        x = F.dropout(x, self.dropout, training=self.training)
        x = self.o_att(x)
        norm_x = F.normalize(x)
        a = norm_x @ norm_x.t() * self.adj
        # loss_gsi2 += (cos_x * a).sum() / cos_x.sum()

        b = cos_x * self.adj
        a = (a > self.tha).float()
        accuracy = (a.view(-1) == self.adj_c.view(-1)).float().mean()
        a = a[mask][:,mask]
        b = (b > self.tha).float()[mask][:,mask]
        loss_gsi = F.binary_cross_entropy(a.view(-1), b.view(-1))

        # print("链路预测准确率："+str(accuracy))
        for j in range(len(xs) - 1):
            for jj in range(j + 1, len(xs)):
                loss += self.loss(xs[j][mask], xs[jj][mask], self.adj[mask][:,mask])
        return x, 0.3 * loss + 0.7 * loss_gsi
    def projection(self, z: torch.Tensor) -> torch.Tensor:
        z = F.elu(self.fc1(z))
        return self.fc2(z)

    def sim(self, z1: torch.Tensor, z2: torch.Tensor):
        z1 = F.normalize(z1)
        z2 = F.normalize(z2)
        return torch.mm(z1, z2.t())
    def nei_con_loss(self,z1: torch.Tensor, z2: torch.Tensor, adj, hidden_norm: bool = True):
        '''neighbor contrastive loss'''
        adj = adj - torch.diag_embed(adj.diag())  # remove self-loop
        adj[adj > 0] = 1
        nei_count = torch.sum(adj, 1) * 2 + 1  # intra-view nei+inter-view nei+self inter-view
        nei_count = torch.squeeze(torch.tensor(nei_count))

        f = lambda x: torch.exp(x / self.tau)
        intra_view_sim = f(self.sim(z1, z1))
        inter_view_sim = f(self.sim(z1, z2))

        loss = (inter_view_sim.diag() + (intra_view_sim.mul(adj)).sum(1) + (inter_view_sim.mul(adj)).sum(1)) / (
                intra_view_sim.sum(1) + inter_view_sim.sum(1) - intra_view_sim.diag())
        loss = loss / nei_count  # divided by the number of positive pairs for each node

        return -torch.log(loss)
    def loss(self, z1: torch.Tensor, z2: torch.Tensor,adj,
             mean: bool = True, batch_size: int = 0):
        h1 = self.projection(z1)
        h2 = self.projection(z2)
        # h1 = z1
        # h2 = z2

        if batch_size == 0:
            l1 = self.nei_con_loss(h1, h2, adj)
            l2 = self.nei_con_loss(h2, h1, adj)

        ret = (l1 + l2) * 0.5
        ret = ret.mean() if mean else ret.sum()

        return ret


#原版本
class NCLA(Module):
    def __init__(self, raw_infeatures, out_features, threshold=0.0, k=15, adj=[]):
        super(NCLA, self).__init__()
        self.in_features = raw_infeatures
        self.out_features = out_features
        self.k = k

        self.adj = adj
        self.acc = 0
        self.maacc = 0

        self.threshold = threshold

        self.dropout = 0.5
        self.tau: float = 0.3

        self.nheads = 4

        self.attentions = [GraphAttentionLayer(raw_infeatures, out_features, dropout=0.5, alpha=0.2, concat=True)
                           for _ in range(self.nheads)]
        self.attentions2 = [GraphAttentionLayer(out_features, out_features, dropout=0.5, alpha=0.2, concat=True)
                           for _ in range(self.nheads)]

        for i, attention in enumerate(self.attentions):
            self.add_module('attention_{}'.format(i), attention)

        for i, attention in enumerate(self.attentions2):
            self.add_module('attention2_{}'.format(i), attention)

        self.fc1 = torch.nn.Linear(out_features, out_features)
        self.fc2 = torch.nn.Linear(out_features, out_features)



    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.W.size(1))
        self.W.data.uniform_(-stdv, stdv)
    def forward(self, features, update=False, epoch=0):
        loss = 0
        xs = []
        T_x = features
        adj = self.adj
        for i in range(len(self.attentions)):
            x = T_x
            x = self.attentions[i](x, adj)
            x = F.dropout(x, self.dropout, training=self.training)
            x = self.attentions2[i](x, adj)
            xs.append(x)
        x = torch.cat(xs, dim=1)
        # print("链路预测准确率："+str(accuracy))
        for j in range(len(xs) - 1):
            for jj in range(j + 1, len(xs)):
                loss += self.loss(xs[j], xs[jj], self.adj)
        return x, loss
    def projection(self, z: torch.Tensor) -> torch.Tensor:
        z = F.elu(self.fc1(z))
        return self.fc2(z)

    def sim(self, z1: torch.Tensor, z2: torch.Tensor):
        z1 = F.normalize(z1)
        z2 = F.normalize(z2)
        return torch.mm(z1, z2.t())
    def nei_con_loss(self,z1: torch.Tensor, z2: torch.Tensor, adj, hidden_norm: bool = True):
        '''neighbor contrastive loss'''
        adj = adj - torch.diag_embed(adj.diag())  # remove self-loop
        adj[adj > 0] = 1
        nei_count = torch.sum(adj, 1) * 2 + 1  # intra-view nei+inter-view nei+self inter-view
        nei_count = torch.squeeze(torch.tensor(nei_count))

        f = lambda x: torch.exp(x / self.tau)
        intra_view_sim = f(self.sim(z1, z1))
        inter_view_sim = f(self.sim(z1, z2))

        loss = (inter_view_sim.diag() + (intra_view_sim.mul(adj)).sum(1) + (inter_view_sim.mul(adj)).sum(1)) / (
                intra_view_sim.sum(1) + inter_view_sim.sum(1) - intra_view_sim.diag())
        loss = loss / nei_count  # divided by the number of positive pairs for each node

        return -torch.log(loss)
    def loss(self, z1: torch.Tensor, z2: torch.Tensor,adj,
             mean: bool = True, batch_size: int = 0):
        h1 = self.projection(z1)
        h2 = self.projection(z2)
        # h1 = z1
        # h2 = z2

        if batch_size == 0:
            l1 = self.nei_con_loss(h1, h2, adj)
            l2 = self.nei_con_loss(h2, h1, adj)

        ret = (l1 + l2) * 0.5
        ret = ret.mean() if mean else ret.sum()

        return ret
class Robust_final4(Module):
    def __init__(self, raw_infeatures, out_features, threshold=0.0, k=15, adj=[]):
        super(Robust_final4, self).__init__()
        self.in_features = raw_infeatures
        self.out_features = out_features
        self.k = k

        self.order = 3
        self.adj = adj
        self.union_adj = [union_adjacency_matrices(self.adj.clone(), i + 1) for i in range(1, self.order)]

        self.acc = 0
        self.maacc = 0

        self.modellayers = nn.Sequential()
        self.threshold = threshold

        self.dropout = 0.5
        self.tau: float = 0.3

        self.nheads = 4
        self.aug_num = 2

        self.attentions = [GraphAttentionLayer(out_features, out_features, dropout=0.5, alpha=0.2, concat=True)
                           for _ in range(self.nheads)]
        self.attentions2 = GraphAttentionLayer(out_features*self.nheads, out_features, dropout=0.5, alpha=0.2, concat=True)

        for i, attention in enumerate(self.attentions):
            self.add_module('attention_{}'.format(i), attention)

        self.fc1 = torch.nn.Linear(out_features, out_features)
        self.fc2 = torch.nn.Linear(out_features, out_features)

        self.in_att = nn.Linear(raw_infeatures, out_features)
        self.o_att = nn.Linear(out_features, out_features)


    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.W.size(1))
        self.W.data.uniform_(-stdv, stdv)

    def common_indicates(self, top_k_indices, d, device):
        # 求出n个索引的公共mask
        # 首先把索引转换为集合
        top_k_sets = [set(indices.tolist()) for indices in top_k_indices]

        # 计算n个集合的交集
        common_indices = set.intersection(*top_k_sets)

        # 转换为mask
        common_mask = torch.zeros(d, dtype=torch.bool).to(device)
        common_mask[list(common_indices)] = True
        return common_mask

    # 按照概率矩阵A采样边，构造两个增广图
    def sample_graph(self,A,first_graph = None):
        # 生成一个与A相同大小的随机矩阵
        random_matrix = torch.rand_like(A)

        if first_graph is None:
        # 生成一个采样矩阵，当随机值小于对应的概率值时，保留边
            sampled_matrix = (random_matrix < A).float()
        else:
            sampled_matrix = ((random_matrix < A) & (first_graph == 0)).float()
        return sampled_matrix

    def forward(self, features, update=False, epoch=0):
        loss = 0
        xs = []
        if update:
            loop = self.aug_num
        else:
            adj = self.adj
            loop = self.aug_num

        T_x = features
        T_x = F.elu(self.in_att(T_x))


        for i in range(loop):
            if loop > 1:
                # adj = self.adj
                adj = self.union_adj[(self.order-2)-int(epoch/100)]
                # adj = adj * self.sample_graph(cos_x)
            x = T_x
            x = torch.cat([att(x, adj) for att in self.attentions], dim=1)
            x = F.dropout(x, self.dropout, training=self.training)
            x = self.attentions2(x, adj)
            xs.append(x)
            x = F.dropout(x, self.dropout, training=self.training)
            x = self.o_att(x)



            if loop > 1:
                tha = 0.9
                norm_x = F.normalize(x)
                a = norm_x @ norm_x.t() * adj
                norm_x = F.normalize(T_x)
                b = (norm_x @ norm_x.t()) * adj
                a = (a > tha).float()
                b = (b > tha).float()

                if epoch > 300 and epoch % 10 == 0:
                    ## update GRAPH
                    x_dis_mid = a.clone().detach()
                    x_dis_mid1 = x_dis_mid
                    val_, pos_ = torch.topk(x_dis_mid1, int(x_dis_mid.size(0) * (1 - 0.99)))
                    self.adj = torch.where(x_dis_mid1 > val_[:, -1].unsqueeze(1), 1.0, 0.0)
                    # val_, pos_ = torch.topk(x_dis_mid, int(x_dis_mid.size(0) * (1 - 0.995)))
                    # self.adj[x_dis_mid > val_[:, -1].unsqueeze(1)] = 1



                loss_gsi = F.binary_cross_entropy(a.view(-1), b.view(-1))

            # loss_gsi = F.mse_loss(a.view(-1), b.view(-1))
            for j in range(len(xs) - 1):
                for jj in range(j + 1, len(xs)):
                    loss += self.loss(xs[j], xs[jj],adj)
        return x, 0.7 * loss + 0.3 * loss_gsi

    def projection(self, z: torch.Tensor) -> torch.Tensor:
        z = F.elu(self.fc1(z))
        return self.fc2(z)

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

    def nei_con_loss(self,z1: torch.Tensor, z2: torch.Tensor, adj, hidden_norm: bool = True):
        '''neighbor contrastive loss'''
        adj = adj - torch.diag_embed(adj.diag())  # remove self-loop
        adj[adj > 0] = 1
        nei_count = torch.sum(adj, 1) * 2 + 1  # intra-view nei+inter-view nei+self inter-view
        nei_count = torch.squeeze(torch.tensor(nei_count))

        f = lambda x: torch.exp(x / self.tau)
        intra_view_sim = f(self.sim(z1, z1))
        inter_view_sim = f(self.sim(z1, z2))

        loss = (inter_view_sim.diag() + (intra_view_sim.mul(adj)).sum(1) + (inter_view_sim.mul(adj)).sum(1)) / (
                intra_view_sim.sum(1) + inter_view_sim.sum(1) - intra_view_sim.diag())
        loss = loss / nei_count  # divided by the number of positive pairs for each node

        return -torch.log(loss)
    def loss(self, z1: torch.Tensor, z2: torch.Tensor,adj,
             mean: bool = True, batch_size: int = 0):
        h1 = self.projection(z1)
        h2 = self.projection(z2)
        # h1 = z1
        # h2 = z2

        if batch_size == 0:
            l1 = self.nei_con_loss(h1, h2, adj)
            l2 = self.nei_con_loss(h2, h1, adj)

        ret = (l1 + l2) * 0.5
        ret = ret.mean() if mean else ret.sum()

        return ret

class Robust_final2(Module):
    def __init__(self, raw_infeatures, out_features, threshold=0.0, k=15, adj=[]):
        super(Robust_final2, self).__init__()
        self.in_features = raw_infeatures
        self.out_features = out_features
        self.k = k

        self.order = 1
        self.adj = adj
        # self.union_adj = [union_adjacency_matrices(self.adj.clone(), i + 1) for i in range(self.order-1, self.order)]

        self.acc = 0
        self.maacc = 0

        self.modellayers = nn.Sequential()
        self.threshold = threshold

        self.dropout = 0.5
        self.tau: float = 0.3

        self.nheads = 4
        self.aug_num = self.nheads

        self.attentions = [GraphAttentionLayer(out_features, out_features, dropout=0.5, alpha=0.2, concat=True)
                           for _ in range(self.nheads)]
        self.attentions2 = [GraphAttentionLayer(out_features, out_features, dropout=0.5, alpha=0.2, concat=True)
                           for _ in range(self.nheads)]
        for i, attention in enumerate(self.attentions):
            self.add_module('attention_{}'.format(i), attention)
        for i, attention in enumerate(self.attentions2):
            self.add_module('attention2_{}'.format(i), attention)

        self.fc1 = torch.nn.Linear(out_features, out_features)
        self.fc2 = torch.nn.Linear(out_features, out_features)

        self.in_att = nn.Linear(raw_infeatures, out_features)
        self.o_att = nn.Linear(out_features*self.nheads, out_features)


    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.W.size(1))
        self.W.data.uniform_(-stdv, stdv)

    def common_indicates(self, top_k_indices, d, device):
        # 求出n个索引的公共mask
        # 首先把索引转换为集合
        top_k_sets = [set(indices.tolist()) for indices in top_k_indices]

        # 计算n个集合的交集
        common_indices = set.intersection(*top_k_sets)

        # 转换为mask
        common_mask = torch.zeros(d, dtype=torch.bool).to(device)
        common_mask[list(common_indices)] = True
        return common_mask

    # 按照概率矩阵A采样边，构造两个增广图
    def sample_graph(self,A,first_graph = None):
        # 生成一个与A相同大小的随机矩阵
        random_matrix = torch.rand_like(A)

        if first_graph is None:
        # 生成一个采样矩阵，当随机值小于对应的概率值时，保留边
            sampled_matrix = (random_matrix < A).float()
        else:
            sampled_matrix = ((random_matrix < A) & (first_graph == 0)).float()
        return sampled_matrix

    def forward(self, features, update=False, epoch=0):
        loss = 0
        xs = []
        if update:
            loop = self.aug_num
        else:
            adj = self.adj
            loop = self.aug_num

        T_x = features
        T_x = F.elu(self.in_att(T_x))


        for i in range(loop):
            if loop > 1:
                # adj = self.adj
                adj = self.adj
                # adj = adj * self.sample_graph(cos_x)
            x = T_x
            x = self.attentions[i](x, adj)
            x = F.dropout(x, self.dropout, training=self.training)
            x = self.attentions2[i](x, adj)
            xs.append(x)

        x = torch.cat(xs, dim=1)
        x = F.dropout(x, self.dropout, training=self.training)
        x = self.o_att(x)



        if loop > 1:
            tha = 0.9
            norm_x = F.normalize(x)
            a = norm_x @ norm_x.t() * adj
            norm_x = F.normalize(T_x)
            b = (norm_x @ norm_x.t()) * adj
            a = (a > tha).float()
            b = (b > tha).float()

            if epoch > 300 and epoch % 10 == 0:
                ## update GRAPH
                x_dis_mid = a.clone().detach()
                x_dis_mid1 = x_dis_mid
                val_, pos_ = torch.topk(x_dis_mid1, int(x_dis_mid.size(0) * (1 - 0.99)))
                self.adj = torch.where(x_dis_mid1 > val_[:, -1].unsqueeze(1), 1.0, 0.0)
                # val_, pos_ = torch.topk(x_dis_mid, int(x_dis_mid.size(0) * (1 - 0.995)))
                # self.adj[x_dis_mid > val_[:, -1].unsqueeze(1)] = 1



            loss_gsi = F.binary_cross_entropy(a.view(-1), b.view(-1))

            # loss_gsi = F.mse_loss(a.view(-1), b.view(-1))
            for j in range(len(xs) - 1):
                for jj in range(j + 1, len(xs)):
                    loss += self.loss(xs[j], xs[jj],adj)
        return x, 0.7 * loss + 0.3 * loss_gsi

    def projection(self, z: torch.Tensor) -> torch.Tensor:
        z = F.elu(self.fc1(z))
        return self.fc2(z)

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

    def nei_con_loss(self,z1: torch.Tensor, z2: torch.Tensor, adj, hidden_norm: bool = True):
        '''neighbor contrastive loss'''
        adj = adj - torch.diag_embed(adj.diag())  # remove self-loop
        adj[adj > 0] = 1
        nei_count = torch.sum(adj, 1) * 2 + 1  # intra-view nei+inter-view nei+self inter-view
        nei_count = torch.squeeze(torch.tensor(nei_count))

        f = lambda x: torch.exp(x / self.tau)
        intra_view_sim = f(self.sim(z1, z1))
        inter_view_sim = f(self.sim(z1, z2))

        loss = (inter_view_sim.diag() + (intra_view_sim.mul(adj)).sum(1) + (inter_view_sim.mul(adj)).sum(1)) / (
                intra_view_sim.sum(1) + inter_view_sim.sum(1) - intra_view_sim.diag())
        loss = loss / nei_count  # divided by the number of positive pairs for each node

        return -torch.log(loss)
    def loss(self, z1: torch.Tensor, z2: torch.Tensor,adj,
             mean: bool = True, batch_size: int = 0):
        h1 = self.projection(z1)
        h2 = self.projection(z2)
        # h1 = z1
        # h2 = z2

        if batch_size == 0:
            l1 = self.nei_con_loss(h1, h2, adj)
            l2 = self.nei_con_loss(h2, h1, adj)

        ret = (l1 + l2) * 0.5
        ret = ret.mean() if mean else ret.sum()

        return ret

class Robust_final(Module):
    def __init__(self, raw_infeatures, out_features, threshold=0.0, k=15, adj=[]):
        super(Robust_final, self).__init__()
        self.in_features = raw_infeatures
        self.out_features = out_features
        self.k = k

        self.order = 1
        self.adj = adj
        self.union_adj = [union_adjacency_matrices(self.adj.clone(), i + 1) for i in range(self.order-1, self.order)]

        self.acc = 0
        self.maacc = 0

        self.modellayers = nn.Sequential()
        self.threshold = threshold

        self.warmup_num = 300
        self.P_gra_sel = 0.995
        self.dropout = 0.5
        self.tau: float = 0.3


        self.delay = 10
        self.nheads = 4
        self.aug_num = self.nheads

        self.attentions = [GraphAttentionLayer(raw_infeatures, out_features, dropout=0.5, alpha=0.2, concat=True)
                           for _ in range(self.nheads)]
        self.attentions2 = [GraphAttentionLayer(out_features, out_features, dropout=0.5, alpha=0.2, concat=True)
                           for _ in range(self.nheads)]
        for i, attention in enumerate(self.attentions):
            self.add_module('attention_{}'.format(i), attention)
        for i, attention in enumerate(self.attentions2):
            self.add_module('attention2_{}'.format(i), attention)

        self.gc = GraphConvolution(out_features, out_features)
        self.gc2 = GraphConvolution(out_features, out_features)
        self.fc1 = torch.nn.Linear(out_features, out_features)
        self.fc2 = torch.nn.Linear(out_features, out_features)

        self.in_att = nn.Linear(raw_infeatures, out_features)
        self.o_att = nn.Linear(out_features, out_features)


        self.out_att = GraphAttentionLayer(out_features, out_features, dropout=0.5, alpha=0.2,
                                           concat=False)

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.W.size(1))
        self.W.data.uniform_(-stdv, stdv)

    def common_indicates(self, top_k_indices, d, device):
        # 求出n个索引的公共mask
        # 首先把索引转换为集合
        top_k_sets = [set(indices.tolist()) for indices in top_k_indices]

        # 计算n个集合的交集
        common_indices = set.intersection(*top_k_sets)

        # 转换为mask
        common_mask = torch.zeros(d, dtype=torch.bool).to(device)
        common_mask[list(common_indices)] = True
        return common_mask

    # 按照概率矩阵A采样边，构造两个增广图
    def sample_graph(self,A,first_graph = None):
        # 生成一个与A相同大小的随机矩阵
        random_matrix = torch.rand_like(A)

        if first_graph is None:
        # 生成一个采样矩阵，当随机值小于对应的概率值时，保留边
            sampled_matrix = (random_matrix < A).float()
        else:
            sampled_matrix = ((random_matrix < A) & (first_graph == 0)).float()
        return sampled_matrix

    def forward(self, features, update=False, epoch=0):
        loss_gsi = 0
        loss = 0

        xs = []
        indices_change = []
        indices_change2 = []

        if update:
            loop = self.aug_num
        else:
            adj = self.adj
            loop = self.aug_num
        all_indicates = []

        T_x = features
        # T_x = F.elu(self.in_att(T_x))

        for i in range(loop):
            if loop > 1:
                # adj = self.adj
                adj = self.union_adj[0]
                # adj = adj * self.sample_graph(cos_x)
            x = T_x
            x, att = self.attentions[i](x, adj)

            norm_x = F.normalize(x)
            cos_x = norm_x @ norm_x.t()
            _, indices = torch.topk(cos_x.sum(1), k=self.k, largest=True)

            x = F.dropout(x, self.dropout, training=self.training)
            x, att2 = self.attentions2[i](x, adj)
            xs.append(x)
            final_cos = att2
            loss_gsi += (cos_x[indices][:,indices] * att2[indices][:,indices]).sum() / cos_x[indices][:,indices].sum()

            all_indicates.append(torch.topk(final_cos.sum(1), k=self.k, largest=True)[1])
            if loop > 1:
                if epoch > self.warmup_num and epoch % self.delay == 0:
                    ## update GRAPH
                    x_dis_mid = cos_x.clone().detach()
                    x_dis_mid1 = x_dis_mid * self.adj
                    val_, pos_ = torch.topk(x_dis_mid1, int(x_dis_mid.size(0) * (1 - self.P_gra_sel)))
                    indices_change.append(x_dis_mid1 > val_[:, -1].unsqueeze(1))

                    x_dis_mid2 = x_dis_mid
                    val_, pos_ = torch.topk(x_dis_mid2, 5)
                    indices_change2.append(x_dis_mid2 > val_[:, -1].unsqueeze(1))
        if loop > 1:
            mask = self.common_indicates(all_indicates, adj.shape[0], adj.device)
            for j in range(len(xs) - 1):
                for jj in range(j + 1, len(xs)):
                    loss += self.loss(xs[j][mask], xs[jj][mask],adj[mask][:,mask])
            if epoch > self.warmup_num and epoch % self.delay == 0:
                final_mask = None
                final_mask_add = None
                for i in range(len(indices_change)):
                    if final_mask is None:
                        final_mask = indices_change[i]
                        final_mask_add = indices_change2[i]
                    else:
                        final_mask *= indices_change[i]
                        final_mask_add *= indices_change2[i]

                print(final_mask_add.sum())

                print("修改前："+str(self.adj_clone.sum()))
                self.adj = torch.where(final_mask, 1.0, 0.0)
                print("修改后："+str(final_mask.sum()))
                self.adj[final_mask_add] = 1.0

                self.union_adj = [union_adjacency_matrices(self.adj, i + 1) for i in range(self.order-1, self.order)]
                print("\n --> A new loop after graph update")
        return torch.cat(xs, dim=1), 0.7 * loss + 0.3 * loss_gsi

    def projection(self, z: torch.Tensor) -> torch.Tensor:
        z = F.elu(self.fc1(z))
        return self.fc2(z)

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

    def nei_con_loss(self,z1: torch.Tensor, z2: torch.Tensor, adj, hidden_norm: bool = True):
        '''neighbor contrastive loss'''
        adj = adj - torch.diag_embed(adj.diag())  # remove self-loop
        adj[adj > 0] = 1
        nei_count = torch.sum(adj, 1) * 2 + 1  # intra-view nei+inter-view nei+self inter-view
        nei_count = torch.squeeze(torch.tensor(nei_count))

        f = lambda x: torch.exp(x / self.tau)
        intra_view_sim = f(self.sim(z1, z1))
        inter_view_sim = f(self.sim(z1, z2))

        loss = (inter_view_sim.diag() + (intra_view_sim.mul(adj)).sum(1) + (inter_view_sim.mul(adj)).sum(1)) / (
                intra_view_sim.sum(1) + inter_view_sim.sum(1) - intra_view_sim.diag())
        loss = loss / nei_count  # divided by the number of positive pairs for each node

        return -torch.log(loss)
    def loss(self, z1: torch.Tensor, z2: torch.Tensor,adj,
             mean: bool = True, batch_size: int = 0):
        h1 = self.projection(z1)
        h2 = self.projection(z2)
        # h1 = z1
        # h2 = z2

        if batch_size == 0:
            l1 = self.nei_con_loss(h1, h2, adj)
            l2 = self.nei_con_loss(h2, h1, adj)

        ret = (l1 + l2) * 0.5
        ret = ret.mean() if mean else ret.sum()

        return ret