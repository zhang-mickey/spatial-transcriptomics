import os

os.environ["TORCH_EXTENSIONS_DIR"] = "/tmp/torch_extensions"
import torch

print("PyTorch compiled with:", torch.version.cuda)  # 12.1
print("System CUDA:", torch.cuda.is_available())
import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torchvision.transforms as tf
from tqdm import tqdm
from predict import *
from HIST2ST import *
from dataset import ViT_HER2ST, ViT_SKIN
from scipy.stats import pearsonr, spearmanr
from torch.utils.data import DataLoader
from pytorch_lightning.loggers import TensorBoardLogger
from copy import deepcopy as dcp
from collections import defaultdict as dfd
from sklearn.metrics import adjusted_rand_score as ari_score
from sklearn.metrics.cluster import normalized_mutual_info_score as nmi_score
import scipy.sparse as sp
import matplotlib.pyplot as plt
from HETrans import *
import argparse
from utils import pcc_loss
from utils import AvgMeter
import torch.nn.functional as F

try:
    from torch_geometric.data import Data

    print("成功导入 PyG")
    from torch_geometric import __version__

    print(f"PyG 版本: {__version__}")
except Exception as e:
    import traceback

    print("导入失败，错误详情:")
    print(traceback.format_exc())
    print("\n附加诊断信息:")
    import torch

    print(f"PyTorch 版本: {torch.__version__}")
    print(f"CUDA 可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA 版本: {torch.version.cuda}")
        print(f"当前设备: {torch.cuda.current_device()}")
from torch_geometric.loader import DataLoader
from torch_geometric.loader import ClusterData, ClusterLoader, NeighborLoader
# https://github.com/pyg-team/pytorch_geometric
# https://pytorch-geometric.readthedocs.io/en/latest/modules/loader.html#torch_geometric.loader.ClusterLoader
# batch_size = 256
# from utils import Cal_Spatial_Net
import scanpy as sc

parser = argparse.ArgumentParser()
parser.add_argument('--gpu', type=int, default=2, help='the id of gpu.')
parser.add_argument('--fold', type=int, default=5, help='dataset fold.')
parser.add_argument('--seed', type=int, default=12000, help='random seed.')
parser.add_argument('--epochs', type=int, default=5, help='number of epochs.')
parser.add_argument('--name', type=str, default='hist2ST', help='prefix name.')
parser.add_argument('--data', type=str, default='her2st', help='dataset name:{"her2st","cscc"}.')
parser.add_argument('--logger', type=str, default='../logs/my_logs', help='logger path.')
parser.add_argument('--lr', type=float, default=1e-5, help='learning rate.')
parser.add_argument('--dropout', type=float, default=0.2, help='dropout.')

parser.add_argument('--bake', type=int, default=1, help='the number of augmented images.')
parser.add_argument('--lamb', type=float, default=0.5, help='the loss coef of self-distillation.')

parser.add_argument('--nb', type=str, default='F', help='zinb or nb loss.')
parser.add_argument('--zinb', type=float, default=0.25, help='the loss coef of zinb.')

parser.add_argument('--prune', type=str, default='Grid', help='how to prune the edge:{"Grid","NA"}')
parser.add_argument('--policy', type=str, default='mean', help='the aggregation way in the GNN .')
parser.add_argument('--neighbor', type=int, default=4, help='the number of neighbors in the GNN.')
parser.add_argument('--batch_size', type=int, default=128, help='the batch size.')

parser.add_argument('--tag', type=str, default='5-7-2-8-4-16-32',
                    help='hyper params: kernel-patch-depth1-depth2-depth3-heads-channel,'
                         'depth1-depth2-depth3 are the depth of Convmixer, Multi-head layer in Transformer, and GNN, respectively'
                         'patch is the value of kernel_size and stride in the path embedding layer of Convmixer'
                         'kernel is the kernel_size in the depthwise of Convmixer module'
                         'heads are the number of attention heads in the Multi-head layer'
                         'channel is the value of the input and output channel of depthwise and pointwise. ')

args = parser.parse_args()

args.tag = '5-7-2-2-1-1-32'
kernel, patch_size, depth1, depth2, depth3, heads, channel = map(lambda x: int(x), args.tag.split('-'))

# nodes = torch.randn(3280, 256) #.to(device)   #节点特征 [Batch_size, num_nodes, dim]
# # edges = torch.randn(1, 12800, 12800, 512) # 边特征 [Batch_size, num_nodes, num_nodes, dim] #edge_dim = 512
# # edges = torch.randn(1, 3280, 3280, 1).to(device) # 边特征 [Batch_size, num_nodes, num_nodes, dim] #edge_dim = 512
# adj = torch.randint(0, 2, (1, 3280, 3280))
# # import numpy as np
# # np.nonzero(adj[0])

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# mask = torch.ones(1, 3280).bool().to(device) ## mask 全为 True 表示这些节点都有效。
# mask[b, i] == True 表示节点 i 在样本 b 中是有效、可参与计算的。

# nodes, edges = model(nodes, edges, mask = mask)
# nodes.shape # (1, 128, 256) - project to R^3 for coordinates


def test_epoch(model, test_loader, epoch, device):
    model.eval()
    with torch.no_grad():
        out_list = []
        # tqdm_object = tqdm(test_loader, total=len(test_loader))
        for batch in test_loader:
            batch.to(device)
            mask = torch.ones(1, batch.x.shape[0]).bool().to(device)

            ### reconstruct sparse adj from edge_index
            edge_weight = torch.ones(batch.edge_index.shape[1])
            num_nodes = batch.x.shape[0]
            import scipy.sparse as sp

            edge_index = batch.edge_index.cpu()
            adj_concat = sp.coo_matrix((edge_weight, (edge_index[0], edge_index[1])), shape=(num_nodes, num_nodes))
            adj_concat = torch.LongTensor(np.expand_dims(adj_concat.toarray(), axis=0)).to(device)

            pred, extra, h = model(batch.image, adj=adj_concat, mask=mask)  # x,extra,h
            out_list.append(pred.squeeze(0)[:batch.batch_size].cpu())

        out_all = torch.cat(out_list, dim=0)
        pred = out_all.detach().numpy()
        adata_pred = ad.AnnData(pred)
    return adata_pred


def clr_normalize_each_cell(adata, inplace=True):
    """Normalize count vector for each cell, i.e. for each row of .X"""

    import numpy as np
    import scipy

    def seurat_clr(x):
        # TODO: support sparseness
        s = np.sum(np.log1p(x[x > 0]))
        exp = np.exp(s / len(x))
        return np.log1p(x / exp)

    if not inplace:
        adata = adata.copy()

    # apply to dense or sparse matrix, along axis. returns dense matrix
    adata.X = np.apply_along_axis(
        seurat_clr, 1, (adata.X.toarray() if scipy.sparse.issparse(adata.X) else np.array(adata.X))
    )
    adata.X = sp.csr_matrix(adata.X)
    return adata


# stpro = sc.read_h5ad("/mnt/disk1/xzhou/data/protein/Breast-protein.h5ad")
stpro = sc.read_h5ad("Breast-protein.h5ad")
stpro.layers['counts'] = stpro.X.copy()
# Cal_Spatial_Net(stpro, rad_cutoff=1.3)
stpro = clr_normalize_each_cell(stpro)

# sc.pp.normalize_total(stpro) #, target_sum=1e4
# sc.pp.log1p(stpro)
# sc.pp.highly_variable_genes(stpro, n_top_genes=1, flavor="seurat_v3") #1000

# stpro = stpro[:, stpro.var['highly_variable']]
# stpro = stpro[:, 'ACTB']


stpro.obsm['pos_pixel'] = stpro.obsm['spatial'] * stpro.uns['spatial']['LCM']['scalefactors']['tissue_hires_scalef']
# pos = pd.DataFrame(stpro.obsm['spatial'], index=stpro.obs_names, columns=['x', 'y'])
# pos_pixel = pd.DataFrame(stpro.obsm['pos_pixel'], index=stpro.obs_names, columns=['pixel_x', 'pixel_y'])

stpro_test = stpro[10500:, :]
stpro_train = stpro[:10500, :]

n_pos = stpro_train.obsm['spatial'].max() + 1

print("max count:", stpro.layers['counts'].max())

centers = stpro.obsm['pos_pixel'].astype(int)
radius = 224 // 4
n_patches = len(centers)
patches = torch.zeros((n_patches, 3, 2 * radius, 2 * radius))
im = torch.Tensor(stpro.uns['spatial']['LCM']['images']['hires'])  # (2140, 2140, 3)
im = im.permute(1, 0, 2)

for i in range(n_patches):
    center = centers[i]
    x, y = center
    patch = im[(x - radius):(x + radius), (y - radius):(y + radius), :]  ## im.shape: [9260, 9912, 3]
    patches[i] = patch.permute(2, 0, 1)  ## torch.Size([3, 112, 112])

patches_train = patches[:10500, ]
patches_test = patches[10500:, ]

model = HETrans(
    depth1=depth1, depth2=depth2, depth3=depth3,
    n_genes=stpro.shape[1], n_pos=n_pos, learning_rate=args.lr,
    kernel_size=kernel, patch_size=patch_size,
    heads=heads, channel=channel, dropout=args.dropout,
    zinb=args.zinb, nb=args.nb == 'T',
    bake=args.bake, lamb=args.lamb,
    policy=args.policy,
).to(device)

print(model)

train_idx = np.arange(10500)
test_idx = np.arange(10500, stpro.shape[0])
adj_train = stpro.uns['adj'][train_idx][:, train_idx]
adj_test = stpro.uns['adj'][test_idx][:, test_idx]

data_train = Data(
    x=torch.FloatTensor(stpro_train.X.toarray()),
    image=torch.FloatTensor(patches_train),
    edge_index=torch.LongTensor(np.array([
        np.nonzero(adj_train.toarray())[0],
        np.nonzero(adj_train.toarray())[1]
    ]))
)

data_test = Data(
    x=torch.FloatTensor(stpro_test.X.toarray()),
    image=torch.FloatTensor(patches_test),
    edge_index=torch.LongTensor(np.array([
        np.nonzero(adj_test.toarray())[0],
        np.nonzero(adj_test.toarray())[1]
    ]))
)
# data_train = Data(x=torch.FloatTensor(stpro_train.X.toarray()), image = torch.FloatTensor(patches_train),
#             edge_index=torch.LongTensor(np.array([np.nonzero(stpro_train.uns['adj'].toarray())[0],
#                                                   np.nonzero(stpro_train.uns['adj'].toarray())[1]])))

# data_test = Data(x=torch.FloatTensor(stpro_test.X.toarray()), image = torch.FloatTensor(patches_test),
#             edge_index=torch.LongTensor(np.array([np.nonzero(stpro_test.uns['adj'].toarray())[0],
#                                                   np.nonzero(stpro_test.uns['adj'].toarray())[1]])))
# data = data.to(device)
# cluster_data = ClusterData(data, num_parts=int(np.ceil(data.num_nodes / batch_size)) * 10,
#                            recursive=False, log=False)
# train_loader = ClusterLoader(cluster_data, batch_size=10, shuffle=True)

# free(): corrupted unsorted chunks
# 10500
# tensor(14856)
print(data_train.num_nodes)
print(data_train.edge_index.max())
data_train.validate()

# num_neighbors = [-1]       # 表示只取一层邻居，并且取所有邻居
# num_neighbors = [10]       # 表示只取一层邻居，并且最多取 10 个
# num_neighbors = [10, 5]    # 表示第一层取 10 个邻居，第二层取 5 个
train_loader = NeighborLoader(data_train, num_neighbors=[-1], batch_size=args.batch_size, shuffle=True)

val_loader = NeighborLoader(data_train, num_neighbors=[-1], batch_size=args.batch_size, shuffle=False)
test_loader = NeighborLoader(data_test, num_neighbors=[-1], batch_size=args.batch_size, shuffle=False)

# optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
optim = torch.optim.Adam(model.parameters(), lr=args.lr)
# StepLR = torch.optim.lr_scheduler.StepLR(optim, step_size=50, gamma=0.9)
# optim_dict = {'optimizer': optim, 'lr_scheduler': StepLR}


loss_meter = AvgMeter()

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
        adj_concat = sp.coo_matrix((edge_weight, (edge_index[0], edge_index[1])), shape=(num_nodes, num_nodes))
        adj_concat = torch.LongTensor(np.expand_dims(adj_concat.toarray(), axis=0)).to(device)

        pred, extra, h = model(batch.image, adj=adj_concat, mask=mask)  # x,extra,h
        # print(nodes_sub.shape) # (1, 128, 256) - project to R^3 for coordinates

        mse_loss = F.mse_loss(pred.squeeze(0)[:batch.batch_size], batch.x[:batch.batch_size])
        pcc_loss_value = pcc_loss(pred.squeeze(0)[:batch.batch_size], batch.x[:batch.batch_size])

        bake_loss = 0
        if args.bake > 0:  # Self-distillation mechanism
            bake_x = []
            for i in range(args.bake):  ### augmented args.bake samples
                new_patch = model.tf(batch.image.squeeze(0)).unsqueeze(0)
                x_aug, _, h_aug = model(new_patch.squeeze(0), adj=adj_concat, mask=mask, aug=True)
                bake_x.append((x_aug.unsqueeze(0), h_aug.unsqueeze(0)))

            new_pred = model.distillation(bake_x)
            bake_loss += F.mse_loss(new_pred, pred) + 0.1 * pcc_loss(new_pred, pred)

        loss = mse_loss + 0.1 * pcc_loss_value + args.lamb * bake_loss  # + self.zinb * zinb_loss + self.lamb * bake_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optim.step()

        count = batch.batch_size
        loss_meter.update(loss.item(), count)

    if epoch % 10 == 0:
        # Evaluate the model
        model.eval()
        with torch.no_grad():
            adata_gt = ad.AnnData(stpro_train.X.toarray())
            adata_pred = test_epoch(model, val_loader, epoch, device)
            R_train = get_R(adata_pred, adata_gt)[0]

            adata_pred = test_epoch(model, test_loader, epoch, device)
            adata_gt = ad.AnnData(stpro_test.X.toarray())
            R_test = get_R(adata_pred, adata_gt)[0]
            print(epoch, 'PCC train:', np.round(np.nanmean(R_train), 4),
                  'test', np.round(np.nanmean(R_test), 4), " mse_loss:", np.round(loss_meter.avg, 4))

adata_gt = ad.AnnData(stpro_train.X.toarray())
adata_pred = test_epoch(model, val_loader, epoch, device)
R_train = get_R(adata_pred, adata_gt)[0]

adata_pred = test_epoch(model, test_loader, epoch, device)
adata_gt = ad.AnnData(stpro_test.X.toarray())
R_test = get_R(adata_pred, adata_gt)[0]
print(epoch, 'PCC train:', np.round(np.nanmean(R_train), 4),
      'test', np.round(np.nanmean(R_test), 4), " mse_loss:", np.round(loss_meter.avg, 4))

adata_pred.obsm['spatial'] = stpro_test.obsm['spatial']
adata_pred.var_names = stpro_test.var_names  # ['ACTB']

plt.rcParams['font.sans-serif'] = "Arial"
plt.rcParams["figure.figsize"] = (3, 3)
plt.rcParams['font.size'] = 10
plt.rcParams['legend.handletextpad'] = 0.01
# plt.rcParams['legend.labelspacing'] = 0.1
fig, ax = plt.subplots(1, 2, figsize=(8, 3), gridspec_kw={'wspace': 0.2, 'hspace': 0.1})

spot_size = 1.0
sc.pl.spatial(adata_pred, color=['ACTB'], cmap="viridis", show=False, frameon=False, spot_size=spot_size, vmax='p99',
              vmin='p1', ax=ax[0])
sc.pl.spatial(stpro_test, color=['ACTB'], cmap="viridis", show=False, frameon=False, spot_size=spot_size, vmax='p99',
              vmin='p1', ax=ax[1])
plt.save()

pred[pred < 0] = 0

adata_pred = ad.AnnData(pred)
adata_gt = ad.AnnData(stpro_test.X.toarray())
# adata_gt.obsm['spatial'] = ct

R = get_R(adata_pred, adata_gt)[0]
print('Pearson Correlation:', np.nanmean(R))