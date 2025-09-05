import math

from torch import nn
from torch.nn import Parameter
from torch.nn.modules.module import Module
import torch.nn.functional as F

import torch

from Robust_Utils import union_adjacency_matrices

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

    def __init__(self, in_channels, key_channels, head_count, value_channels, adj):
        super().__init__()
        self.in_channels = in_channels
        self.key_channels = key_channels
        self.head_count = head_count
        self.value_channels = value_channels
        self.adj = adj
        self.p1 = 0.85
        self.p2 = 0.7
        self.p3 = 0.85
        self.tha = 0.85

        self.keys = nn.Linear(in_channels, key_channels)
        self.queries = nn.Linear(in_channels, key_channels)
        self.values = nn.Linear(in_channels, value_channels)

        self.attentions = [GraphAttentionLayer(self.key_channels // self.head_count, self.key_channels // self.head_count, dropout=0.5, alpha=0.2, concat=True)
                           for _ in range(self.head_count)]


        for i, attention in enumerate(self.attentions):
            self.add_module('attention_{}'.format(i), attention)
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
            attended_value = query @ context



            attended_value = self.attentions[i](attended_value,self.adj)

            attended_values.append(attended_value)

        aggregated_values2 = torch.cat(attended_values, dim=1)
        attention = self.reprojection(aggregated_values2)
        return attention, attended_values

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
    def __init__(self, d_model, heads,adj, dropout=0.1):
        super().__init__()
        self.norm_1 = Norm(d_model)
        self.norm_2 = Norm(d_model)
        self.effectattn = EfficientAttention(in_channels = d_model, key_channels =d_model, head_count =heads, value_channels = d_model, adj= adj)
        self.ff = FeedForward(d_model, dropout=dropout)
        self.dropout_1 = nn.Dropout(dropout)
        self.dropout_2 = nn.Dropout(dropout)

    def forward(self, x):
        x2 = F.normalize(x)
        x_pre, xs = self.effectattn(x2)
        x = x + x_pre
        x2 = F.normalize(x)
        x = x + self.dropout_2(self.ff(x2))
        return F.elu(x), xs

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



#原版本
class Robust_main(Module):
    def __init__(self, raw_infeatures, out_features, threshold=0.0, k=15, adj=[]):
        super(Robust_main, self).__init__()
        self.in_features = raw_infeatures
        self.out_features = out_features
        self.adj = adj
        # self.union_adj = [union_adjacency_matrices(self.adj.clone(), i + 1) for i in range(1, self.order)]
        self.acc = 0
        self.maacc = 0

        self.p1 = 0.85
        self.p2 = 0.7
        self.p3 = 0.85
        self.tha = 0.85

        self.dropout = 0.5
        self.tau: float = 0.3

        self.fc1 = torch.nn.Linear(40, out_features)
        self.fc2 = torch.nn.Linear(out_features, out_features)

        self.in_att = nn.Linear(raw_infeatures, out_features)
        self.o_att = nn.Linear(out_features, out_features)

        self.gloabal_layers = EncoderLayer(out_features, 4, adj, 0.4)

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
        x,xs = self.gloabal_layers(T_x)
        mask = self.adj.sum(1) > 0

        x = F.dropout(x, self.dropout, training = self.training)
        x = self.o_att(x)
        norm_x = F.normalize(x)
        a = norm_x @ norm_x.t() * self.adj
        # loss_gsi2 += (cos_x * a).sum() / cos_x.sum()

        b = cos_x * self.adj
        a = (a > self.tha).float()
        a = a[mask][:, mask]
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