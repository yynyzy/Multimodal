from functools import partial

import torch
import torch.nn as nn

'''
class PatchEmbedding 图像序列化模块

  image_size            :图片像素 224*224
  patch_size            :每个patch的大小 16*16
  in_channel            :输入通道数
  embed_dim             :嵌入维度
  layer_norm            :归一化层
'''

class PatchEmbedding(nn.Module):
  def __init__(
      self,
      image_size = 224,
      patch_size = 16,
      in_channel = 3,
      embed_dim = 768,
      layer_norm = None
    ):

    super().__init__()
    image_size = (image_size, image_size)
    patch_size = (patch_size, patch_size)
    self.image_size = image_size
    self.patch_size = patch_size
    self.grid_size = (image_size[0] // patch_size[0], image_size[1] // patch_size[1])
    self.num_patches = self.grid_size[0] * self.grid_size[1]
    # 输入通道 3，输出通道 768，卷积核大小 16*16，步长 16
    #一个patch 16*16*3 -> 768, num_patches = 14 * 14 = 196, 一张224*224图经过卷积层再展平后变为 196*768
    self.proj = nn.Conv2d(in_channel, embed_dim, kernel_size=patch_size, stride=patch_size) # Batch,3,224,224 -> Batch,768, 14, 14
    self.norm = layer_norm(embed_dim) if layer_norm else nn.Identity()

  def forward(self, x):
    B, C, H, W = x.shape
    assert (H == self.image_size[0] and W == self.image_size[1]), (
        f"input img {H}x{W} doesn't match model "
        f"{self.image_size[0]}x{self.image_size[1]}"
    )

    # 将 batch, 768, 14, 14 -> batch, 768, 196 -> batch, 196, 768
    x = self.proj(x).flatten(2).transpose(1,2)
    x = self.norm(x) #归一化

    return x


'''
class Attention 注意力模块

  dim                  :输入的特征维度
  nums_heads           :注意力头数
  qkv_scale            :qkv缩放因子,减小方差，默认 head_dim**-0.5
  qkv_bias             :qkv偏置
  attn_dropout         :注意力权重丢弃率
  proj_dropout         :输出投影丢弃率
'''

class Attention(nn.Module):
  def __init__(
      self,
      dim,
      nums_heads = 8,
      qkv_scale = None,
      qkv_bias = False,
      attn_dropout = 0.,
      proj_dropout = 0.
    ):
    super().__init__()
    self.dim = dim
    self.nums_heads = nums_heads
    head_dim = dim // nums_heads # 每个注意力头的dim
    self.qkv_scale = qkv_scale or head_dim ** -0.5
    self.qkv = nn.Linear(dim, dim*3, bias = qkv_bias)
    self.attn_drop = nn.Dropout(attn_dropout)
    self.proj = nn.Linear(dim, dim) # 将多个注意力头concat，然后映射，使信息互相融合
    self.proj_drop = nn.Dropout(proj_dropout)


  '''
    B             :Batch
    N             :patch数量 + 1，这里+1的是 vit 的CLS token
    C             :每个patch的特征维度 (768)
    C//nums_head  :每个注意力头的特征维度 (96)
  '''
  def forward(self, x):
    B, N, C = x.shape

    '''
    [B, N, 3*C] -> [B, N, 3, nums_heads, C//nums_heads] -> [3, B, nums_heads, N,  C//nums_heads]

    将 3*C => [3, nums_heads, C//nums_heads]。  3*768 通过reshape拆成 3 * 8 * 96。

    permute(2,0,3,1,4)： 因为 q@k^T，只会把矩阵的最后两位做矩阵乘法，前面作为批次。[3, B, nums_heads, N,  C//nums_heads]，3会拆成q,k,v三个矩阵，q、k矩阵将按 B批次，nums_heads数量的注意力头依次进行 [N,C//nums_heads]*[N,C//nums_heads] 得到 [B,nums_heads,N,N]
    '''
    qkv = self.qkv(x).reshape(B, N, 3, self.nums_heads, C// self.nums_heads).permute(2,0,3,1,4)
    # q\k\v shape: [B, nums_heads, N,  C//nums_heads]
    q, k ,v = qkv[0], qkv[1], qkv[2]

    attn = (q @ k.transpose(-2,-1)) * self.qkv_scale # [B, nums_heads, N, N]
    attn = attn.softmax(dim=-1)
    attn = self.attn_drop(attn)

    #[B, num_heads, N, N] @ [B, num_heads, N,  C//nums_heads] = [B, num_heads, N,  C//nums_heads] 每个头都根据权重，提取出了自己认为最重要的信息。
    # 通过 transpose() => [B, N, num_heads,  C//nums_heads],reshape合并8个注意力头为一个768的特征维度[B,N,C]
    x = (attn @ v).transpose(1,2).reshape(B,N,C)

    x = self.proj(x)
    x = self.proj_drop(x)
    return x

'''
class Mlp 多层感知机模块
in_features         :输入维度
hidden_features     :隐藏层维度
out_features        :输出维度
act_layer           :激活函数
dropout             :输出投影丢弃率
'''

class Mlp(nn.Module):
  def __init__(self, in_features, hidden_features = None, out_features = None, act_layer = nn.GELU, dropout = 0.):
    super().__init__()
    # 无指定则默认的 hidden_features 与 out_features
    out_features = out_features or in_features
    hidden_features = hidden_features or in_features

    self.fc1 = nn.Linear(in_features, hidden_features)
    self.act = act_layer()
    self.fc2 = nn.Linear(hidden_features, out_features)
    self.drop = nn.Dropout(dropout)

  def forward(self, x):
    x = self.fc1(x)
    x = self.act(x)
    x = self.drop(x)
    x = self.fc2(x)
    x = self.drop(x)
    return x


# 随机深度丢弃
class DropPath(nn.Module):
    def __init__(self, drop_prob = 0., training = False):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if not self.training or self.drop_prob == 0.:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # 保持维度一致
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()  # 二值化,向下取整，>1取0，<1取0

        # 对x每个值除以保留概率，再乘以随机张量
        output = x.div(keep_prob) * random_tensor
        return output


'''
class Block  封装的计算核心模块

  dim:                :每个token的维度
  nums_heads          :注意力头数
  qkv_scale = None    :qkv缩放因子,减小方差，默认 head_dim**-0.5
  qkv_bias = False    :qkv偏置
  attn_dropout = 0.   :注意力权重丢弃率
  proj_dropout = 0.   :proj_dropout
  mlp_ration          :mlp隐藏层维度与输入维度的比值,默认4
  act_layer           :激活函数
  norm_layer          :归一化层（nn.LayerNorm）
  drop_path_ration    :随机深度丢弃率

Dropout 是“微观”的神经元级别丢弃，而 DropPath 是“宏观”的网络路径级别丢弃
'''

class Block(nn.Module):
  def __init__(
      self,
      dim,
      nums_heads,
      qkv_scale = None,
      qkv_bias = False,
      attn_dropout = 0.,
      proj_dropout = 0.,
      mlp_ration = 4.,
      act_layer = nn.GELU,
      norm_layer = nn.LayerNorm,
      drop_path_ration = 0.
    ):
    super().__init__()
    self.norm1 = norm_layer(dim)
    self.norm2 = norm_layer(dim)
    mlp_hidden_features = int(dim * mlp_ration)
    self.attention = Attention(dim, nums_heads, qkv_scale, qkv_bias, attn_dropout, proj_dropout)
    self.mlp = Mlp(dim, mlp_hidden_features, dim, act_layer, proj_dropout)
    self.drop_path = DropPath(drop_path_ration) if drop_path_ration > 0. else nn.Identity()

  def forward(self, x):
    x = x + self.drop_path(self.attention(self.norm1(x)))
    x = x + self.drop_path(self.mlp(self.norm2(x)))
    return x


class VisionTransformer(nn.Module):
  def __init__(
      self,
      # 1000 种类别
      nums_classes = 1000,

      # 模型深度（Block数量）
      depth = 12,

      # 图像序列化模块
      embed_layer = PatchEmbedding,

      # PatchEmbedding 参数
      image_size = 224,
      patch_size = 16,
      in_channel = 3,
      embed_dim = 768, # 特征维度768！

      # Block 参数
      nums_heads = 8,
      qkv_scale = None,
      qkv_bias = False,
      attn_dropout = 0.,
      proj_dropout = 0.,
      mlp_ration = 4.,
      act_layer = None,
      norm_layer = None,
      drop_path_ration = 0.,

      # 是否启用知识蒸馏
      distilled = False,
      # 最终分类器之前进行一次额外的降维/升维和非线性变换
      representation_size = None
      ):
    super().__init__()
    self.nums_classes = nums_classes
    # nums_features 网络最终输出的特征向量的维度
    self.embed_dim = self.nums_features = embed_dim

    # 经过 PatchEmbedding 图片特征编码
    self.patch_embed = embed_layer(image_size, patch_size, in_channel, embed_dim)

   # patch 数量
    nums_patches = self.patch_embed.num_patches

    # 开启 distilled ，添加 1 个 cls token 外再加一个 dist token
    self.nums_tokens = 2 if distilled else 1

    self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
    self.dist_token = nn.Parameter(torch.zeros(1, 1, embed_dim)) if distilled else None # <Deit>
    # 1: Batch Size 的占位符，x + self.pos_embed 时利用广播机制给 x 按 Batch Size给每一个token加 pos_embed
    self.pos_embed = nn.Parameter(torch.zeros(1, nums_patches + self.nums_tokens, embed_dim))
    self.pos_drop = nn.Dropout(proj_dropout)

    norm_layer = norm_layer or partial(nn.LayerNorm, eps = 1e-6)
    act_layer = act_layer or nn.GELU

    # 构建一个 depth 个元素的生成等间距数字序列
    # drop_path_ration = 0.1，depth = 3, 则dpr = [0, 0.05, 0.1]
    dpr = [x.item() for x in torch.linspace(0, drop_path_ration,depth)]

    self.block = nn.Sequential(*[Block(
      embed_dim,
      nums_heads,
      qkv_scale,
      qkv_bias,
      attn_dropout,
      proj_dropout,
      mlp_ration,
      act_layer,
      norm_layer,
      drop_path_ration = dpr[i], # 越后面的Block的drop_path_ration 越大，因为浅层主要提取底层通用特征drop的概率要越小否则随意丢弃会学不到基础信息，深层提取高级语义特征容易过拟合
    ) for i in range(depth)])

    self.norm = norm_layer(embed_dim)

    if representation_size and not distilled:
      self.has_logits = True
      self.nums_features = representation_size
      # 在MLP后，为了兼容不使用 nn.Sequential(fc=.., ac=..)的写法
      self.pre_logits = nn.Sequential(
        nn.Linear(embed_dim, representation_size),
        nn.Tanh()
      )
    else:
      self.has_logits = False
      self.pre_logits = nn.Identity()

    # 分类头，用于最后的分类决策。 特征维度 => 分类数量
    self.head =nn.Linear(self.nums_features, nums_classes) if nums_classes > 0 else nn.Identity()

    # <Deit>
    self.dist_head = None
    if distilled:
      self.dist_head = nn.Linear(embed_dim, nums_classes) if nums_classes > 0 else nn.Identity()

    # 初始化权重
    nn.init.trunc_normal_(self.pos_embed, mean = 0, std = 0.02)
    nn.init.trunc_normal_(self.cls_token, mean = 0, std = 0.02)

    # <Deit>
    if self.dist_head is not None:
       nn.init.trunc_normal_(self.dist_head, mean = 0, std = 0.02)

    self.apply(_init_vit_weights_)

  def forward_features(self, x):
    # B, 196, 768
    x = self.patch_embed(x)
    # 1, 1, 768 -> B, 1, 768
    # expand() -1表示该维度不变
    cls_token = self.cls_token.expand(x.shape[0], -1, -1)

    if self.dist_token is None:
      # 按 1 维度concat -> B, 197， 768
      x = torch.cat((cls_token, x), dim = 1)
    else:
      # <Deit>    在 patch上拼接cls_token和 dist_token
      x = torch.cat((cls_token, self.dist_token.expand(x.shape[0], -1, -1), x), dim = 1)

    # 将位置编码与图像特征相加
    x = self.pos_drop(x + self.pos_embed)
    x = self.block(x)
    x = self.norm(x)

    # x[:,0] 取二维数组第1维的所有元素，即第一个cls_token
    if self.dist_token is None:
      return self.pre_logits(x[:,0])
    else:
      return x[:,0], x[:,1]

  def forward(self, x):
    x = self.forward_features(x)

    # <Deit>
    if self.dist_head is not None:
      # 分别通过 head全联接层和dist_head全联接层
      x, dist_x = self.head(x[0]), self.dist_head(x[1])
      # 训练模式但不是脚本模式
      if  self.training and not torch.jit.is_scripting():
        return x, dist_x
    else:
      # 全联接层（分类头）
      x = self.head(x)

    return x

def _init_vit_weights_(m):
  if isinstance(m, nn.Linear):
    # 截断正态分布
    nn.init.trunc_normal_(m.weight, std=.01)
    if m.bias is not None:
      nn.init.zeros_(m.bias)
  elif isinstance(m, nn.Conv2d):
      # kaiming 正态分布
      nn.init.kaiming_normal_(m.weight, mode='fan_out')
      if m.bias is not None:
        nn.init.zeros_(m.bias)
  elif isinstance(m, nn.LayerNorm):
      nn.init.zeros_(m.bias)
      nn.init.ones_(m.weight)


# imageSize = 224 patchSize = 16
def vit_base(nums_classes: int = 1000, pretrained = False):
  model = VisionTransformer(
    nums_classes,
    depth=12,
    image_size = 224,
    patch_size = 16,
    in_channel = 3,
    embed_dim = 768,
    representation_size = None,
    embed_layer = PatchEmbedding,
    nums_heads = 8,
    qkv_scale = None,
    qkv_bias = True, # 为了加载网上官方预训练权重
    attn_dropout = 0.,
    proj_dropout = 0.,
    mlp_ration = 4.,
    act_layer = None,
    norm_layer = None,
    drop_path_ration = 0.,
    distilled = False
  )

  return model
