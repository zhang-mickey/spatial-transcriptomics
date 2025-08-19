import os

os.environ["TORCH_EXTENSIONS_DIR"] = "/tmp/torch_extensions"
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torchvision.transforms as tf
from torchvision import models
from tqdm import tqdm
from scipy.stats import pearsonr, spearmanr
from torch.utils.data import DataLoader
from pytorch_lightning.loggers import TensorBoardLogger
from copy import deepcopy as dcp
from collections import defaultdict as dfd
from sklearn.metrics import adjusted_rand_score as ari_score
from sklearn.metrics.cluster import normalized_mutual_info_score as nmi_score
import scipy.sparse as sp
import matplotlib.pyplot as plt
import argparse
import torch.nn.functional as F
from tqdm import tqdm
from torch_geometric.data import Data
from torch_geometric import __version__
from torch_geometric.loader import DataLoader
from torch_geometric.loader import ClusterData, ClusterLoader, NeighborLoader
import scanpy as sc
import sys

sys.path.append('..')

from lib.choose_backbone import choose_backbone
from Hist2ST.predict import *
from Hist2ST.HIST2ST import *
from Hist2ST.HETrans import *
from Hist2ST.utils import pcc_loss
from Hist2ST.utils import AvgMeter
from Hist2ST.dataset import ViT_HER2ST, ViT_SKIN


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
        pred = out_all.detach().cpu().numpy()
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


parser = argparse.ArgumentParser()
# model
parser.add_argument('--backbone', type=str, default='efficientvit_backbone_b0', help='backbone name.')
parser.add_argument('--gpu', type=int, default=2, help='the id of gpu.')
parser.add_argument('--fold', type=int, default=5, help='dataset fold.')
parser.add_argument('--seed', type=int, default=1, help='random seed.')
parser.add_argument('--epochs', type=int, default=10, help='number of epochs.')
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

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

stpro = sc.read_h5ad("../Hist2ST-pro/Breast-protein.h5ad")
stpro.layers['counts'] = stpro.X.copy()
# Cal_Spatial_Net(stpro, rad_cutoff=1.3)
stpro = clr_normalize_each_cell(stpro)

stpro.obsm['pos_pixel'] = stpro.obsm['spatial'] * stpro.uns['spatial']['LCM']['scalefactors']['tissue_hires_scalef']
# pos = pd.DataFrame(stpro.obsm['spatial'], index=stpro.obs_names, columns=['x', 'y'])
# pos_pixel = pd.DataFrame(stpro.obsm['pos_pixel'], index=stpro.obs_names, columns=['pixel_x', 'pixel_y'])

stpro_train = stpro[:10500, :]
stpro_test = stpro[10500:, :]

# obsm['spatial'] (N, 2) 的数组，代表每个 spot 的二维坐标 (x, y)
n_pos = stpro_train.obsm['spatial'].max() + 1

# crop each spot image to 112x112 pixels using the center coordinates of each spot.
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

model = choose_backbone('mamba').to(device)

print(model)

# mamba (batch_size, seq_len, d_model)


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

train_data = data_train.to(device)
test_data = data_test.to(device)

cnn = models.resnet18(pretrained=True)
cnn.fc = nn.Identity()
with torch.no_grad():
    feats = cnn(train_data.image)

# Step 3: add positional encoding
pos = torch.FloatTensor(stpro_train.obsm['spatial'])  # (n_spots, 2)
pos_embed = nn.Linear(2, 512)(pos)  # project to same dim as features
tokens = feats + pos_embed

tokens = tokens.unsqueeze(0)  # (1, L, 512)

output = model(tokens)
