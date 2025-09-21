import warnings
import torch
import torch.nn.functional as F
from torch import nn
if __name__ == '__main__':
    import sys
    import os
    sys.path.append(os.path.abspath('.'))
from backbone.resnet import ResNet18, ResNet34, ResNet50
from backbone.context_modules import get_context_module
from backbone.model_utils import ConvBNAct, Swish, Hswish, SqueezeAndExcitation
from backbone.decoder import Decoder
from einops import rearrange


class PrototypePromptEncoder(nn.Module):

    def __init__(self):
        super(PrototypePromptEncoder, self).__init__()
        num_classes = 3
        feat_dim_in = 512
        self.prototypes = nn.Embedding(num_classes, feat_dim_in)
        self.feature_encoder = nn.Sequential(
            nn.Conv2d(512*3, 512*3, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(512*3, 2048, kernel_size=1),
            nn.ReLU(),
        )

    def forward(self, features):
        cls_prompts = self.prototypes.weight.unsqueeze(-1)
        cls_prompts = torch.stack([cls_prompts for _ in range(features.shape[0])], dim=0)   # B 3 512 1
        B, _, H, W = features.shape
        M = cls_prompts.size(1)
        features = rearrange(features, 'b c h w -> b (h w) c')                              # B 1024 512
        features = torch.stack([features for _ in range(cls_prompts.size(1))], dim=1)

        sim = torch.matmul(features, cls_prompts)
        feat =  features + features*sim
        
        # compute dense embeddings
        feat = rearrange(feat,'b m (h w) c -> b (m c) h w', h=H, w=W)         # B*M 512 H W 
        embeddings = self.feature_encoder(feat)

        return embeddings


class CNNEncoder(nn.Module):
    def __init__(self,
                 height=256,
                 width=480,
                 num_classes=3,
                 encoder='resnet34',
                 encoder_block='BasicBlock',
                 channels_decoder=None,  # default: [128, 128, 128]
                 pretrained_on_imagenet=True,
                 pretrained_dir='/results_nas/moko3016/'
                                'moko3016-efficient-rgbd-segmentation/'
                                'imagenet_pretraining',
                 activation='relu',
                 encoder_decoder_fusion='add',
                 context_module='ppm',
                 nr_decoder_blocks=None,  # default: [1, 1, 1]
                 weighting_in_encoder='None',
                 upsampling='bilinear'):
        super(CNNEncoder, self).__init__()

        if channels_decoder is None:
            channels_decoder = [1024, 512, 256]
        if nr_decoder_blocks is None:
            nr_decoder_blocks = [1, 1, 1]

        self.weighting_in_encoder = weighting_in_encoder

        self.activation = nn.ReLU(inplace=True)
        self.first_conv = ConvBNAct(4, 3, kernel_size=3, stride=2)
        self.sam_conv = nn.Sequential(ConvBNAct(256, 512, kernel_size=3,
                                                 stride=2),
                                       ConvBNAct(512, 512, kernel_size=3,
                                                 stride=2))
        self.feature_conv = ConvBNAct(512*3, 128*2, kernel_size=1, stride=1)
        self.fuse_conv = ConvBNAct(128*2, 128, kernel_size=1, stride=1)
        

        self.mid_conv = ConvBNAct(512 + 256, 512, kernel_size=1,
                                  activation=self.activation)
        self.mid_img_conv = ConvBNAct(512, 256, kernel_size=1,
                                      activation=self.activation)
        # encoder
        self.encoder = ResNet50(
            pretrained_on_imagenet=pretrained_on_imagenet,
            activation=self.activation
        )
        self.channels_decoder_in = self.encoder.down_32_channels_out

        # decoder
        self.decoder = Decoder(
            channels_in=self.channels_decoder_in,
            channels_decoder=channels_decoder,
            activation=self.activation,
            nr_decoder_blocks=nr_decoder_blocks,
            encoder_decoder_fusion=encoder_decoder_fusion,
            upsampling_mode=upsampling,
            num_classes=num_classes
        )

        self.sam_encoder = PrototypePromptEncoder()

    def forward(self, image, depth, sam_feature):
        imgs = torch.cat([image, depth[:,None]], dim=1)
        image = self.first_conv(imgs)
        sam_feature = self.sam_conv(sam_feature)    # B 512 32 32
        sam_feature = self.sam_encoder(sam_feature) # B M 512 32 32

        out, skip3, skip2, skip1 = self.encoder(image) 
        # out: [B 2048 32 32] skip3:[B 1024 64,64] skip2:[B 512 128,128] skip1:[B 256 256,256]
        
        fused_out = out + sam_feature
        enc_outs = [fused_out, skip3, skip2, skip1]
        down_outs, dec_outs = self.decoder(enc_outs=enc_outs)
        # enc_outs: [B,2048,32,32],[B,1024,64,64],[B,512,128,128][B,256,256,256]
        # dec_outs: [B,1024,64,64],[B,512,128,128],[B,256,256,256]
        # down_outs: [B,3,32,32],[B,3,64,64],[B,3,128,128],[B,3,256,256]
        enc_outs.reverse()
        dec_outs.reverse()
        # features = enc_outs+dec_outs
        # features = features[1:4]
        return enc_outs, dec_outs, down_outs
    
    
if __name__ == '__main__':
    model = CNNEncoder()
    imgs = torch.zeros([2,3,1024,1024])
    depth = torch.zeros([2,1024,1024])
    sam_feature = torch.zeros([2,256,64,64])
    # sam = sam_model_registry["vit_b"](
    #         checkpoint="sam_path/sam_vit_b_01ec64.pth")
    # sam_encoder = sam.image_encoder
    # sam_feature = sam_encoder(imgs)                     # B 256 64 64
    features, down_outs = model(imgs, depth, sam_feature)
    
    