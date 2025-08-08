import warnings
warnings.filterwarnings('ignore')

import torch
import numpy as np
import pytorch_lightning as pl
import torchvision.transforms as tf
from tqdm import tqdm
from predict import *
from HIST2ST import *
from HETrans import *
from dataset import ViT_HER2ST, ViT_SKIN
from scipy.stats import pearsonr,spearmanr
from torch.utils.data import DataLoader
from pytorch_lightning.loggers import TensorBoardLogger
from copy import deepcopy as dcp
from collections import defaultdict as dfd
from sklearn.metrics import adjusted_rand_score as ari_score
from sklearn.metrics.cluster import normalized_mutual_info_score as nmi_score
import argparse
from utils import pcc_loss

import warnings
warnings.filterwarnings('ignore')


parser = argparse.ArgumentParser()
parser.add_argument('--gpu', type=int, default=2, help='the id of gpu.')
parser.add_argument('--fold', type=int, default=5, help='dataset fold.')
parser.add_argument('--seed', type=int, default=12000, help='random seed.')
parser.add_argument('--epochs', type=int, default=350, help='number of epochs.')
parser.add_argument('--name', type=str, default='hist2ST', help='prefix name.')
parser.add_argument('--data', type=str, default='her2st', help='dataset name:{"her2st","cscc"}.')
parser.add_argument('--logger', type=str, default='../logs/my_logs', help='logger path.')
parser.add_argument('--lr', type=float, default=1e-4, help='learning rate.')
parser.add_argument('--dropout', type=float, default=0.2, help='dropout.')

parser.add_argument('--bake', type=int, default=5, help='the number of augmented images.')
parser.add_argument('--lamb', type=float, default=0.5, help='the loss coef of self-distillation.')


parser.add_argument('--nb', type=bool, default='True', help='zinb or nb loss.')
parser.add_argument('--zinb', type=float, default=0.25, help='the loss coef of zinb.')

parser.add_argument('--prune', type=str, default='Grid', help='how to prune the edge:{"Grid","NA"}')
parser.add_argument('--policy', type=str, default='mean', help='the aggregation way in the GNN .')
parser.add_argument('--neighbor', type=int, default=4, help='the number of neighbors in the GNN.')

parser.add_argument('--tag', type=str, default='5-7-2-8-4-16-32',
                    help='hyper params: kernel-patch-depth1-depth2-depth3-heads-channel,'
                         'depth1-depth2-depth3 are the depth of Convmixer, Multi-head layer in Transformer, and GNN, respectively'
                         'patch is the value of kernel_size and stride in the path embedding layer of Convmixer'
                         'kernel is the kernel_size in the depthwise of Convmixer module'
                         'heads are the number of attention heads in the Multi-head layer'
                         'channel is the value of the input and output channel of depthwise and pointwise. ')

args = parser.parse_args()

args.tag = '5-7-2-2-1-1-32'
kernel, patch_size, depth1, depth2, depth3, heads, channel = map(lambda x:int(x), args.tag.split('-'))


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


# nodes = torch.randn(3280, 256) #.to(device)   #节点特征 [Batch_size, num_nodes, dim]
# # edges = torch.randn(1, 12800, 12800, 512) # 边特征 [Batch_size, num_nodes, num_nodes, dim] #edge_dim = 512
# # edges = torch.randn(1, 3280, 3280, 1).to(device) # 边特征 [Batch_size, num_nodes, num_nodes, dim] #edge_dim = 512
# adj = torch.randint(0, 2, (1, 3280, 3280))
# # import numpy as np
# # np.nonzero(adj[0])

device='cuda:1'
# mask = torch.ones(1, 3280).bool().to(device) ## mask 全为 True 表示这些节点都有效。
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


# from utils import Cal_Spatial_Net
import scanpy as sc
stpro = sc.read_h5ad("/mnt/disk1/xzhou/data/protein/Breast-protein.h5ad")
stpro.layers['counts'] = stpro.X.astype('int').copy()
# Cal_Spatial_Net(stpro, rad_cutoff=1.3)
sc.pp.normalize_total(stpro) #, target_sum=1e4
sc.pp.log1p(stpro)
sc.pp.highly_variable_genes(stpro, n_top_genes=1, flavor="seurat_v3")  #1000

stpro = stpro[:, stpro.var['highly_variable']]
import pandas as pd
stpro.obsm['pos_pixel'] = stpro.obsm['spatial'] * stpro.uns['spatial']['LCM']['scalefactors']['tissue_hires_scalef']
# pos = pd.DataFrame(stpro.obsm['spatial'], index=stpro.obs_names, columns=['x', 'y'])
# pos_pixel = pd.DataFrame(stpro.obsm['pos_pixel'], index=stpro.obs_names, columns=['pixel_x', 'pixel_y'])
stpro_test = stpro[10500:, :].copy()
stpro_train = stpro[:10500, :]
n_pos = stpro_train.obsm['spatial'].max() + 1 ## 横坐标或纵坐标最多只有64个spot


model = HETrans(
    depth1=depth1, depth2=depth2, depth3=depth3,
    n_genes=stpro.shape[1], n_pos=n_pos, learning_rate=args.lr,
    kernel_size=kernel, patch_size=patch_size,
    heads=heads, channel=channel, dropout=args.dropout,
    zinb=args.zinb, nb=args.nb=='T',
    bake=args.bake, lamb=args.lamb,
    policy=args.policy,
).to(device)

### SiGra-main/SiGra_model/train_transformer.py   每次训练一个切片时的dataloader
# for adata in adatas:
#     data, img = Transfer_img_Data(adata_Vars)
#     gene_dim = data.x.shape[1]
#     img_dim = img.x.shape[1]
#     data.x = torch.cat([data.x, img.x], dim=1)
#     datas.append(data)
#     # imgs.append(img)
#
# loader = DataLoader(datas, batch_size=1, shuffle=False)

# from torch_geometric.data import HeteroData
# data = HeteroData()
# # Create two node types "paper" and "author" holding a feature matrix:
# data['paper'].x = torch.randn(num_papers, num_paper_features)
# data['author'].x = torch.randn(num_authors, num_authors_features)

### from BLEEP-main/dataset.py 每次迭代都旋转图片，做数据增强，增加泛化性
# def transform(self, image):
#     image = Image.fromarray(image)
#     # Random flipping and rotations
#     if random.random() > 0.5:
#         image = TF.hflip(image)
#     if random.random() > 0.5:
#         image = TF.vflip(image)
#     angle = random.choice([180, 90, 0, -90])
#     image = TF.rotate(image, angle)
#     return np.asarray(image)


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

patches_train = patches[:10500,]
patches_test = patches[10500:,]

data_train = Data(x=torch.FloatTensor(stpro_train.X.toarray()), image = torch.FloatTensor(patches_train),
            edge_index=torch.LongTensor(np.array([np.nonzero(stpro_train.uns['adj'].toarray())[0],
                                                  np.nonzero(stpro_train.uns['adj'].toarray())[1]])))

data_test = Data(x=torch.FloatTensor(stpro_test.X.toarray()), image = torch.FloatTensor(patches_test),
            edge_index=torch.LongTensor(np.array([np.nonzero(stpro_test.uns['adj'].toarray())[0],
                                                  np.nonzero(stpro_test.uns['adj'].toarray())[1]])))
# data = data.to(device)

batch_size = 128
# cluster_data = ClusterData(data, num_parts=int(np.ceil(data.num_nodes / batch_size)) * 10,
#                            recursive=False, log=False)
# train_loader = ClusterLoader(cluster_data, batch_size=10, shuffle=True)
train_loader = NeighborLoader(data_train, num_neighbors=[-1], batch_size=batch_size,  shuffle=True)
val_loader = NeighborLoader(data_train, num_neighbors=[-1], batch_size=batch_size,  shuffle=False)
test_loader = NeighborLoader(data_test, num_neighbors=[-1], batch_size=batch_size,  shuffle=False)

# optim = torch.optim.AdamW( model.parameters(), lr=args.lr, weight_decay=1e-3)
optim = torch.optim.Adam(model.parameters(), lr=args.lr)
# StepLR = torch.optim.lr_scheduler.StepLR(optim, step_size=50, gamma=0.9)
# optim_dict = {'optimizer': optim, 'lr_scheduler': StepLR}


from utils import AvgMeter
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

        pred, extra, h = model(batch.image, adj = adj_concat, mask = mask)  #x,extra,h
        # print(nodes_sub.shape) # (1, 128, 256) - project to R^3 for coordinates

        mse_loss = F.mse_loss(pred.squeeze(0)[:batch.batch_size], batch.x[:batch.batch_size])
        pcc_loss_value = pcc_loss(pred.squeeze(0)[:batch.batch_size], batch.x[:batch.batch_size])

        # self.log('mse_loss', mse_loss, on_epoch=True, prog_bar=True, logger=True)
        bake_loss = 0
        if args.bake > 0:  # Self-distillation mechanism
            bake_x = []
            for i in range(args.bake):  ### augmented args.bake samples
                new_patch = model.tf(batch.image.squeeze(0)).unsqueeze(0)
                x_aug, _, h_aug = model(new_patch.squeeze(0), adj=adj_concat, mask=mask, aug = True)
                bake_x.append((x_aug.unsqueeze(0), h_aug.unsqueeze(0)))

            new_pred = model.distillation(bake_x)
            bake_loss += F.mse_loss(new_pred, pred) + 0.1*pcc_loss(new_pred, pred)
            # self.log('bake_loss', bake_loss, on_epoch=True, prog_bar=True, logger=True)

        # zinb_loss = 0
        # if args.zinb > 0:
        #     if args.nb:
        #         r, p = extra
        #         zinb_loss = NB_loss(raw_counts.squeeze(0), r, p)
        #     else:
        #         m, d, p = extra
        #         zinb_loss = ZINB_loss(raw_counts.squeeze(0), m, d, p, sfs.squeeze(0))
        #     # self.log('zinb_loss', zinb_loss, on_epoch=True, prog_bar=True, logger=True)

        loss = mse_loss + 0.1*pcc_loss_value + args.lamb * bake_loss #+ self.zinb * zinb_loss + self.lamb * bake_loss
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


### PyG 实现
# import torch
# import torch.nn.functional as F
# from torch_geometric.nn import TransformerConv
#
# class GraphTransformer(torch.nn.Module):
#     def __init__(self, in_channels, hidden_channels, out_channels):
#         super().__init__()
#         self.conv1 = TransformerConv(in_channels, hidden_channels)
#         self.conv2 = TransformerConv(hidden_channels, out_channels)
#
#     def forward(self, x, edge_index):
#         x = self.conv1(x, edge_index)
#         x = F.relu(x)
#         x = self.conv2(x, edge_index)
#         return F.log_softmax(x, dim=1)

# x = torch.randn(10, 5)
# edge_index = torch.tensor([[0,1,1,2],[1,0,2,1]], dtype=torch.long)
# # adj = torch.randn(12800, 12800).astype('int')
# # edge_index = np.nonzero(adata.uns['adj'])
#
# model = GraphTransformer(5, 16, 3)
# output = model(x, edge_index)
# print(output.shape)