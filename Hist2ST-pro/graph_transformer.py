import torch
from torch import nn, einsum
from einops import rearrange, repeat

from rotary_embedding_torch import RotaryEmbedding, apply_rotary_emb

# helpers

def exists(val):
    return val is not None

def default(val, d):
    return val if exists(val) else d

List = nn.ModuleList

# normalizations

class PreNorm(nn.Module):
    def __init__(
        self,
        dim,
        fn
    ):
        super().__init__()
        self.fn = fn
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, *args, **kwargs):
        x = self.norm(x)
        return self.fn(x, *args,**kwargs)

# gated residual

class Residual(nn.Module):
    def forward(self, x, res):
        return x + res

class GatedResidual(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(dim * 3, 1, bias = False),
            nn.Sigmoid()
        )

    def forward(self, x, res):
        gate_input = torch.cat((x, res, x - res), dim = -1)
        gate = self.proj(gate_input)
        return x * gate + res * (1 - gate)

# attention

class Attention(nn.Module):
    def __init__(
        self,
        dim,
        pos_emb = None,
        dim_head = 64,
        heads = 8,
        edge_dim = None
    ):
        super().__init__()
        edge_dim = default(edge_dim, dim)

        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head ** -0.5

        self.pos_emb = pos_emb

        self.to_q = nn.Linear(dim, inner_dim)
        self.to_kv = nn.Linear(dim, inner_dim * 2)
        self.edges_to_kv = nn.Linear(edge_dim, inner_dim)

        self.to_out = nn.Linear(inner_dim, dim)

    def forward(self, nodes, edges, mask = None):
        h = self.heads

        q = self.to_q(nodes)
        k, v = self.to_kv(nodes).chunk(2, dim = -1)

        e_kv = self.edges_to_kv(edges)

        q, k, v, e_kv = map(lambda t: rearrange(t, 'b ... (h d) -> (b h) ... d', h = h), (q, k, v, e_kv))

        if exists(self.pos_emb):
            freqs = self.pos_emb(torch.arange(nodes.shape[1], device = nodes.device))
            freqs = rearrange(freqs, 'n d -> () n d')
            q = apply_rotary_emb(freqs, q)
            k = apply_rotary_emb(freqs, k)

        ek, ev = e_kv, e_kv

        k, v = map(lambda t: rearrange(t, 'b j d -> b () j d '), (k, v))
        k = k + ek
        v = v + ev

        sim = einsum('b i d, b i j d -> b i j', q, k) * self.scale

        if exists(mask):
            mask = rearrange(mask, 'b i -> b i ()') & rearrange(mask, 'b j -> b () j')
            mask = repeat(mask, 'b i j -> (b h) i j', h = h)
            max_neg_value = -torch.finfo(sim.dtype).max
            sim.masked_fill_(~mask, max_neg_value)

        attn = sim.softmax(dim = -1)
        out = einsum('b i j, b i j d -> b i d', attn, v)
        out = rearrange(out, '(b h) n d -> b n (h d)', h = h)
        return self.to_out(out)

# optional feedforward

def FeedForward(dim, ff_mult = 4):
    return nn.Sequential(
        nn.Linear(dim, dim * ff_mult),
        nn.GELU(),
        nn.Linear(dim * ff_mult, dim)
    )

class GraphTransformer(nn.Module):
    def __init__(
        self,
        dim,
        depth,
        dim_head = 64,
        edge_dim = None,
        heads = 8,
        gated_residual = True,
        with_feedforwards = False,
        norm_edges = False,
        rel_pos_emb = False,
        accept_adjacency_matrix = False
    ):
        super().__init__()
        self.layers = List([])
        edge_dim = default(edge_dim, dim)
        self.norm_edges = nn.LayerNorm(edge_dim) if norm_edges else nn.Identity()

        self.adj_emb = nn.Embedding(2, edge_dim) if accept_adjacency_matrix else None

        pos_emb = RotaryEmbedding(dim_head) if rel_pos_emb else None

        for _ in range(depth):
            self.layers.append(List([
                List([
                    PreNorm(dim, Attention(dim, pos_emb = pos_emb, edge_dim = edge_dim,
                                           dim_head = dim_head, heads = heads)),
                    GatedResidual(dim)
                ]),
                List([
                    PreNorm(dim, FeedForward(dim)),
                    GatedResidual(dim)
                ]) if with_feedforwards else None
            ]))

    def forward(
        self,
        nodes,
        edges = None,
        adj_mat = None,
        mask = None
    ):
        batch, seq, _ = nodes.shape
        # seq, _ = nodes.shape

        if exists(edges):
            edges = self.norm_edges(edges)

        if exists(adj_mat):
            assert adj_mat.shape == (batch, seq, seq)
            assert exists(self.adj_emb), 'accept_adjacency_matrix must be set to True'
            adj_mat = self.adj_emb(adj_mat.long())

        all_edges = default(edges, 0) + default(adj_mat, 0)

        for attn_block, ff_block in self.layers:
            attn, attn_residual = attn_block
            nodes = attn_residual(attn(nodes, all_edges, mask = mask), nodes)

            if exists(ff_block):
                ff, ff_residual = ff_block
                nodes = ff_residual(ff(nodes), nodes)

        return nodes, edges

if __name__ == '__main__':
    device='cuda:0'
    model = GraphTransformer(
        dim = 256,
        depth = 2,
        edge_dim = 1,             # optional - if left out, edge dimensions is assumed to be the same as the node dimensions above
        heads = 1,
        with_feedforwards = True,   # whether to add a feedforward after each attention layer, suggested by literature to be needed
        gated_residual = True,      # to use the gated residual to prevent over-smoothing
        rel_pos_emb = True,          # set to True if the nodes are ordered, default to False
        accept_adjacency_matrix=True
    ).to(device)

    ## spot不能超过3280，否则内存不够

    nodes = torch.randn(3280, 256)#.to(device)   #节点特征 [Batch_size, num_nodes, dim]
    # edges = torch.randn(1, 12800, 12800, 512) # 边特征 [Batch_size, num_nodes, num_nodes, dim] #edge_dim = 512
    # edges = torch.randn(1, 3280, 3280, 1).to(device) # 边特征 [Batch_size, num_nodes, num_nodes, dim] #edge_dim = 512
    adj = torch.randint(0, 2, (1, 3280, 3280))
    # import numpy as np
    # np.nonzero(adj[0])

    mask = torch.ones(1, 3280).bool().to(device) ## mask 全为 True 表示这些节点都有效。
    # mask[b, i] == True 表示节点 i 在样本 b 中是有效、可参与计算的。

    # nodes, edges = model(nodes, edges, mask = mask)
    # nodes.shape # (1, 128, 256) - project to R^3 for coordinates


    import numpy as np
    import torch.nn.functional as F
    from torch_geometric.data import Data
    from torch_geometric.loader import DataLoader
    from torch_geometric.loader import ClusterData, ClusterLoader, NeighborLoader
    # https://github.com/pyg-team/pytorch_geometric
    # https://pytorch-geometric.readthedocs.io/en/latest/modules/loader.html#torch_geometric.loader.ClusterLoader
    # batch_size = 256

    # # from utils import Cal_Spatial_Net
    # import scanpy as sc
    # stpro = sc.read_h5ad("/mnt/disk1/xzhou/data/protein/Breast-protein.h5ad")
    # stpro.layers['counts'] = stpro.X.copy()
    # # Cal_Spatial_Net(stpro, rad_cutoff=1.3)


    data = Data(x=torch.FloatTensor(nodes),
                edge_index=torch.LongTensor(np.array([torch.nonzero(adj[0]).numpy()[:, 0],
                                                      torch.nonzero(adj[0]).numpy()[:, 1]])))
    data.xx = torch.FloatTensor(nodes)
    # data = data.to(device)

    batch_size = 128
    cluster_data = ClusterData(data, num_parts=int(np.ceil(data.num_nodes / batch_size)) * 10,
                               recursive=False, log=False)
    train_loader = ClusterLoader(cluster_data, batch_size=10, shuffle=True)
    # train_loader = NeighborLoader(data, num_neighbors=[-1], batch_size=batch_size,
    #                                  shuffle=True)

    from tqdm import tqdm
    for epoch in tqdm(range(0, 500)):
        for batch in train_loader:
            model.train()
            # optimizer.zero_grad()
            batch.to(device)
            mask = torch.ones(1, batch.x.shape[0]).bool().to(device)
            # nodes_sub, edges_sub = model(batch.x.unsqueeze(0), batch.edge_index, mask=mask)

            ### reconstruct sparse adj from edge_index
            edge_weight = torch.ones(batch.edge_index.shape[1])
            num_nodes = batch.x.shape[0]
            import scipy.sparse as sp
            edge_index = batch.edge_index.cpu()
            adj_concat =    sp.coo_matrix((edge_weight, (edge_index[0], edge_index[1])), shape=(num_nodes, num_nodes))
            adj_concat = torch.LongTensor(np.expand_dims(adj_concat.toarray(), axis=0)).to(device)

            nodes_sub, edges_sub = model(batch.x.unsqueeze(0), adj_mat = adj_concat, mask = mask)
            # print(nodes_sub.shape) # (1, 128, 256) - project to R^3 for coordinates

            # z, out = model(batch.x, batch.edge_index)
            #
            # loss = F.mse_loss(batch.x, out)
            # loss.backward()
            # torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            # optimizer.step()


    # # import torch
    # # from graph_transformer_pytorch import GraphTransformer
    #
    # model = GraphTransformer(
    #     dim = 256,
    #     depth = 6,
    #     edge_dim = 512,
    #     with_feedforwards = True,
    #     gated_residual = True,
    #     rel_pos_emb = True,
    #     accept_adjacency_matrix = True  # set this to True
    # )
    #
    # nodes = torch.randn(2, 128, 256)
    # adj_mat = torch.randint(0, 2, (2, 128, 128))  ## low = 0，high = 2 表示生成的值 从 0（含）到 2（不含），即只可能是 0 或 1，相当于随机布尔值。
    # mask = torch.ones(2, 128).bool()
    #
    # nodes, edges = model(nodes, adj_mat = adj_mat, mask = mask)
    #
    # nodes.shape # (1, 128, 256) - project to R^3 for coordinates