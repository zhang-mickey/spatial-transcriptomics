import torch
import numpy as np
import pytorch_lightning as pl
import torchvision.transforms as tf
from gcn import *
from NB_module import *
from transformer import *
from scipy.stats import pearsonr
from torch.utils.data import DataLoader
from copy import deepcopy as dcp
from collections import defaultdict as dfd
from sklearn.metrics import adjusted_rand_score as ari_score
from sklearn.metrics.cluster import normalized_mutual_info_score as nmi_score
import scanpy as sc
from sklearn.cluster import KMeans

class convmixer_block(nn.Module):
    def __init__(self,dim,kernel_size):
        super().__init__()
        self.dw=nn.Sequential(
                nn.Conv2d(dim, dim, kernel_size, groups=dim, padding="same"),
                nn.BatchNorm2d(dim),
                nn.GELU(),
                nn.Conv2d(dim, dim, kernel_size, groups=dim, padding="same"),
                nn.BatchNorm2d(dim),
                nn.GELU(),
        ) ## ConvDepthwise
        self.pw=nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1),
            nn.GELU(),
            nn.BatchNorm2d(dim),
        )  ## ConvPointwise
    def forward(self,x):
        x=self.dw(x)+x
        x=self.pw(x)
        return x

# class mixer_transformer(nn.Module):
#     def __init__(self,channel=32, kernel_size=5, dim=1024,
#                  depth1=2, depth2=8, depth3=4,
#                  heads=8, dim_head=64, mlp_dim=1024, dropout = 0.,
#                  policy='mean',gcn=True
#                 ):
#         super().__init__()
#         self.layer1=nn.Sequential(
#             *[convmixer_block(channel,kernel_size) for i in range(depth1)],
#         )
#         self.down=nn.Sequential(
#             nn.Conv2d(channel,channel//8,1,1),
#             nn.Flatten(),
#         )
#         ## The MLP layer is used to project the learned 2D
#         ## image patch into the one-dimensional feature vector of
#         ## size 1024, which will be fed into the Transformer module.
#
#         self.layer2=nn.Sequential(*[attn_block(dim,heads,dim_head,mlp_dim,dropout) for i in range(depth2)])
#         self.layer3=nn.ModuleList([gs_block(dim,dim,policy,gcn) for i in range(depth3)])
#         self.jknet=nn.Sequential(
#             nn.LSTM(dim,dim,2),
#             SelectItem(0),
#         )
#
#     def forward(self,x,ct,adj):
#         x=self.down(self.layer1(x))
#         g = x
#         g=x.unsqueeze(0)
#         g=self.layer2(g+ct).squeeze(0)
#         jk=[]
#         for layer in self.layer3:
#             g=layer(g,adj)
#             jk.append(g.unsqueeze(0))
#         g=torch.cat(jk,0)
#         g=self.jknet(g).mean(0)
#         return g

# class ViT(nn.Module):
#     def __init__(self, channel=32,kernel_size=5,dim=1024,
#                  depth1=2, depth2=8, depth3=4,
#                  heads=8, mlp_dim=1024, dim_head = 64, dropout = 0.,
#                  policy='mean',gcn=True
#                 ):
#         super().__init__()
#         self.dropout = nn.Dropout(dropout)
#         self.transformer = mixer_transformer(
#             channel, kernel_size, dim,
#             depth1, depth2, depth3,
#             heads, dim_head, mlp_dim, dropout,
#             policy,gcn,
#         )
#
#     def forward(self,x,ct,adj):
#         x = self.dropout(x)
#         x = self.transformer(x,ct,adj)
#         return x

# import timm
# class ImageEncoder_ViT(nn.Module):   ## copy from BLEEP-main
#     """
#     Encode images to a fixed size vector
#     """
#
#     def __init__(
#         self, model_name="vit_base_patch32_224", pretrained=False, trainable=True
#     ):
#         super().__init__()
#         self.model = timm.create_model(
#             model_name, pretrained, num_classes=0, global_pool="avg"
#         )
#         for p in self.model.parameters():
#             p.requires_grad = trainable
#
#     def forward(self, x):
#         return self.model(x)


class ViT(nn.Module):
    def __init__(self, *, dim, depth, heads, mlp_dim, dim_head = 64, dropout = 0., emb_dropout = 0.):
        super().__init__()
        self.dropout = nn.Dropout(emb_dropout)
        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)
        self.to_latent = nn.Identity()

    def forward(self, x):
        x = self.dropout(x)
        x = self.transformer(x)
        x = self.to_latent(x)
        return x


class mixer_mlp(nn.Module):
    def __init__(self,channel=32, kernel_size=5, dim=1024,
                 depth1=2, depth2=8, depth3=4,
                 heads=8, dim_head=64, mlp_dim=1024, dropout = 0.,
                 policy='mean',gcn=True
                ):
        super().__init__()
        self.layer1=nn.Sequential(
            *[convmixer_block(channel,kernel_size) for i in range(depth1)]
        )
        self.down=nn.Sequential(
            nn.Conv2d(channel,channel//8,1,1),
            nn.Flatten(),
        )
        ## The MLP layer is used to project the learned 2D
        ## image patch into the one-dimensional feature vector of
        ## size 1024, which will be fed into the Transformer module.

    def forward(self,x):
        x=self.down(self.layer1(x))
        return x


from graph_transformer import GraphTransformer
class HETrans(nn.Module):
    def __init__(self, learning_rate=1e-5, fig_size=112, label=None, 
                 dropout=0.2, n_pos=64, kernel_size=5, patch_size=7, n_genes=785, 
                 depth1=2, depth2=8, depth3=4, heads=16, channel=32, 
                 zinb=0, nb=False, bake=0, lamb=0, policy='mean', 
                ):
        super().__init__()
        # self.save_hyperparameters()
        dim=(fig_size//patch_size)**2*channel//8
        self.learning_rate = learning_rate
        
        self.nb=nb
        self.zinb=zinb
        
        self.bake=bake
        self.lamb=lamb
        
        self.label=label
        self.patch_embedding = nn.Conv2d(3,channel,patch_size,patch_size)

        self.transformer = mixer_mlp(
            channel, kernel_size, dim,
            depth1, depth2, depth3
        )

        ### nn.Embedding(num_embeddings, embedding_dim)
        # nn.Embedding 是一个权重矩阵，形状为 [num_embeddings, embedding_dim]，其中：
        # num_embeddings 是词表大小 / 类别数量（如 10000 个单词）
        # embedding_dim 是每个词或类别的向量维度（如 128）
        # 查表操作：索引 → 向量
        self.x_embed = nn.Embedding(n_pos, dim) #n_pos词典中词的总数，dim词典中每个词的嵌入维度
        self.y_embed = nn.Embedding(n_pos, dim)  #n_pos=64表示横坐标或纵坐标最多只有64个spot
        # self.vit = ViT(
        #     channel=channel, kernel_size=kernel_size, heads=heads,
        #     dim=dim, depth1=depth1,depth2=depth2, depth3=depth3,
        #     mlp_dim=dim, dropout = dropout, policy=policy, gcn=True,
        # )
        # self.vit = ViT(dim=dim, depth=depth2, heads=16, mlp_dim=2*dim, dropout = dropout, emb_dropout = dropout)
        self.graphT = GraphTransformer(
            dim = dim,
            depth = 2,
            edge_dim = 1,             # optional - if left out, edge dimensions is assumed to be the same as the node dimensions above
            heads=1,
            with_feedforwards = True,   # whether to add a feedforward after each attention layer, suggested by literature to be needed
            gated_residual = True,      # to use the gated residual to prevent over-smoothing
            rel_pos_emb = True,          # set to True if the nodes are ordered, default to False
            accept_adjacency_matrix=True
        )

        self.channel=channel
        self.patch_size=patch_size
        self.n_genes=n_genes
        if self.zinb>0:
            if self.nb:
                self.hr=nn.Linear(dim, n_genes)
                self.hp=nn.Linear(dim, n_genes)
            else:
                self.mean = nn.Sequential(nn.Linear(dim, n_genes), MeanAct())
                self.disp = nn.Sequential(nn.Linear(dim, n_genes), DispAct())
                self.pi = nn.Sequential(nn.Linear(dim, n_genes), nn.Sigmoid())
        if self.bake>0:
            self.coef=nn.Sequential(
                nn.Linear(dim,dim),
                nn.ReLU(),
                nn.Linear(dim,1),
            )
        self.gene_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, n_genes),
        )
        self.tf=tf.Compose([
            tf.RandomGrayscale(0.1),
            tf.RandomRotation(90),
            tf.RandomHorizontalFlip(0.2),
        ])

    def forward(self, patches, centers=None, adj=None, aug=False, mask=None):
        # inputchannels cin = 3, output channels n = 32
        # B,N,C,H,W = patches.shape  ## [1, 184, 3, 112, 112] 不同图片有不同的spots数
        N,C,H,W = patches.shape  ## [1, 184, 3, 112, 112] 不同图片有不同的spots数
        patches = patches.reshape(N, C, H, W)
        patches = self.patch_embedding(patches)   # patches.shape [295, 32, 16, 16]

        patches = self.transformer(patches).unsqueeze(0) # torch.Size([1, 14861, 1024])
        # centers_x = self.x_embed(centers[:,:,0])  # centers.shape[1, 295, 2], centers_x.shape [1, 295, 1024]
        # centers_y = self.y_embed(centers[:,:,1])
        x = patches # + centers_x + centers_y  #torch.Size([1, 184, 1024]), [bathsize, spot_num, feature_dim]
        h, _ = self.graphT(x, adj_mat = adj, mask=mask) #torch.Size([1, 184, 1024])
        # h = self.vit(patches, ct, adj)
        x = self.gene_head(h)
        extra=None
        if self.zinb>0:
            if self.nb:
                r=self.hr(h)
                p=self.hp(h)
                extra=(r,p)
            else:
                m = self.mean(h)
                d = self.disp(h)
                p = self.pi(h)
                extra=(m,d,p)
        if aug:
            h=self.coef(h)
        return x,extra,h

    def aug(self,patch,center=None,adj=None):
        bake_x=[]
        for i in range(self.bake):
            new_patch=self.tf(patch.squeeze(0)).unsqueeze(0)
            x,_,h=self(new_patch,center,adj,True)
            bake_x.append((x.unsqueeze(0),h.unsqueeze(0)))
        return bake_x

    def distillation(self,bake_x):
        new_x,coef=zip(*bake_x)
        coef=torch.cat(coef,0)
        new_x=torch.cat(new_x,0)
        coef=F.softmax(coef,dim=0)
        new_x=(new_x*coef).sum(0)
        return new_x

    def training_step(self, batch, batch_idx):
        patch, center, exp, adj, oris, sfs, *_ = batch   #batch size == 1
        adj=adj.squeeze(0)
        exp=exp.squeeze(0)
        pred,extra,h = self(patch, center, adj)  ## patch.shape [1, 184, 3, 112, 112];  center.shape [1, 184, 2]
        
        mse_loss = F.mse_loss(pred, exp)
        self.log('mse_loss', mse_loss,on_epoch=True, prog_bar=True, logger=True)
        bake_loss=0
        if self.bake>0: #Self-distillation mechanism
            bake_x=self.aug(patch,center,adj) #augmented samples
            new_pred=self.distillation(bake_x)
            bake_loss+=F.mse_loss(new_pred,pred)
            self.log('bake_loss', bake_loss, on_epoch=True, prog_bar=True, logger=True)
        zinb_loss=0
        if self.zinb>0:
            if self.nb:
                r,p=extra
                zinb_loss = NB_loss(oris.squeeze(0),r,p)
            else:
                m,d,p=extra
                zinb_loss = ZINB_loss(oris.squeeze(0),m,d,p,sfs.squeeze(0))
            self.log('zinb_loss', zinb_loss,on_epoch=True, prog_bar=True, logger=True)
            
        loss=mse_loss+self.zinb*zinb_loss+self.lamb*bake_loss
        return loss

    def validation_step(self, batch, batch_idx):
        patch, center, exp, adj, oris, sfs, *_ = batch
        def cluster(pred, cls):
            sc.pp.pca(pred)
            sc.tl.tsne(pred)
            kmeans = KMeans(n_clusters=cls, init="k-means++", random_state=0).fit(pred.obsm['X_pca'])
            pred.obs['kmeans'] = kmeans.labels_.astype(str)
            p=pred.obs['kmeans'].to_numpy()
            return p
        
        pred,extra,h = self(patch, center, adj.squeeze(0))
        if self.label is not None:
            adata=sc.AnnData(pred.squeeze().cpu().numpy())
            idx=self.label!='undetermined'
            cls=len(set(self.label))
            x=adata[idx]
            l=self.label[idx]
            predlbl=cluster(x,cls-1)
            self.log('nmi',nmi_score(predlbl,l))
            self.log('ari',ari_score(predlbl,l))
        
        loss = F.mse_loss(pred.squeeze(0), exp.squeeze(0))
        self.log('valid_loss', loss,on_epoch=True, prog_bar=True, logger=True)
        
        pred=pred.squeeze(0).cpu().numpy().T
        exp=exp.squeeze(0).cpu().numpy().T
        r=[]
        for g in range(self.n_genes):
            r.append(pearsonr(pred[g],exp[g])[0])
        R=torch.Tensor(r).mean()
        self.log('R', R, on_epoch=True, prog_bar=True, logger=True)
        return loss

    def configure_optimizers(self):
        # self.hparams available because we called self.save_hyperparameters()
        optim = torch.optim.Adam(self.parameters(), lr=self.learning_rate)
        StepLR = torch.optim.lr_scheduler.StepLR(optim, step_size=50, gamma=0.9)
        optim_dict = {'optimizer': optim, 'lr_scheduler': StepLR}
        return optim_dict
