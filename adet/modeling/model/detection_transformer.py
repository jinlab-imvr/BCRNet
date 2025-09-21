import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from adet.layers.deformable_transformer import DeformableTransformer
from adet.utils.misc import inverse_sigmoid
from adet.modeling.model.utils import MLP
# from backbone.resnet import ResNet50 as Backbone
from backbone.Unet import CNNEncoder as Backbone
from adet.layers.pos_encoding import PositionalEncoding2D


class DETECTION_TRANSFORMER(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.device = torch.device(cfg.MODEL.DEVICE)
        N_steps = cfg.MODEL.TRANSFORMER.HIDDEN_DIM // 2
    
        self.backbone = Backbone()
        self.posembedding = PositionalEncoding2D(N_steps, cfg.MODEL.TRANSFORMER.TEMPERATURE, normalize=True)

        self.d_model = cfg.MODEL.TRANSFORMER.HIDDEN_DIM
        self.nhead = cfg.MODEL.TRANSFORMER.NHEADS
        self.num_encoder_layers = cfg.MODEL.TRANSFORMER.ENC_LAYERS
        self.num_decoder_layers = cfg.MODEL.TRANSFORMER.DEC_LAYERS
        self.dim_feedforward = cfg.MODEL.TRANSFORMER.DIM_FEEDFORWARD
        self.dropout = cfg.MODEL.TRANSFORMER.DROPOUT
        self.activation = "relu"
        self.return_intermediate_dec = True
        self.num_feature_levels = cfg.MODEL.TRANSFORMER.NUM_FEATURE_LEVELS
        self.dec_n_points = cfg.MODEL.TRANSFORMER.ENC_N_POINTS
        self.enc_n_points = cfg.MODEL.TRANSFORMER.DEC_N_POINTS
        self.pos_embed_scale = cfg.MODEL.TRANSFORMER.POSITION_EMBEDDING_SCALE
        self.num_classes = 1
        self.landmark_class = cfg.MODEL.TRANSFORMER.LANDMARK_CLASS # landmark class probobility, is ridge or not

        self.num_proposals = cfg.MODEL.TRANSFORMER.NUM_QUERIES
        self.num_points = cfg.MODEL.TRANSFORMER.NUM_POINTS
        self.bezier_degree = cfg.MODEL.TRANSFORMER.BEZIER_DEGREE
        self.point_embed = nn.Embedding(self.num_proposals * self.num_points * self.landmark_class, self.d_model)
        self.global_token = nn.Embedding(self.num_proposals * self.landmark_class, self.d_model)

        self.transformer = DeformableTransformer(
            temp=cfg.MODEL.TRANSFORMER.TEMPERATURE,
            d_model=self.d_model,
            nhead=self.nhead,
            num_encoder_layers=self.num_encoder_layers,
            num_decoder_layers=self.num_decoder_layers,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout,
            activation=self.activation,
            return_intermediate_dec=self.return_intermediate_dec,
            num_feature_levels=self.num_feature_levels,
            dec_n_points=self.dec_n_points,
            enc_n_points=self.enc_n_points,
            num_proposals=self.num_proposals,
            num_points=self.num_points,
            bezier_degree=self.bezier_degree,
            landmark_class=self.landmark_class
        )

        if self.num_feature_levels > 1:
            if cfg.MODEL.BACKBONE.NAME == 'build_swin_backbone':
                if cfg.MODEL.SWIN.TYPE == 'tiny' or 'small':
                    num_channels = [192, 384, 768]
                else:
                    raise NotImplementedError
            elif cfg.MODEL.BACKBONE.NAME == 'build_vitaev2_backbone':
                if cfg.MODEL.ViTAEv2.TYPE == 'vitaev2_s':
                    num_channels = [128, 256, 512]
                else:
                    raise NotImplementedError
            else:
                num_channels = [256*2, 512*2, 1024*2, 2048]
                # num_channels = [256,512,1024,2048,1024,512,256]
                # num_channels = [512, 1024, 2048]

            num_backbone_outs = len(num_channels)
            input_proj_list = []
            for _ in range(num_backbone_outs):
                in_channels = num_channels[_]
                input_proj_list.append(
                    nn.Sequential(
                        nn.Conv2d(in_channels, self.d_model, kernel_size=1),
                        nn.GroupNorm(32, self.d_model),
                    )
                )
            for _ in range(self.num_feature_levels - num_backbone_outs):
                input_proj_list.append(
                    nn.Sequential(
                        nn.Conv2d(in_channels, self.d_model, kernel_size=3, stride=2, padding=1),
                        nn.GroupNorm(32, self.d_model),
                    )
                )
                in_channels = self.d_model
            self.input_proj = nn.ModuleList(input_proj_list)
        else:
            strides = [32]
            num_channels = [2048]
            self.input_proj = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Conv2d(
                            num_channels[0], self.d_model, kernel_size=1),
                        nn.GroupNorm(32, self.d_model),
                    )
                ]
            )
        for proj in self.input_proj:
            nn.init.xavier_uniform_(proj[0].weight, gain=1)
            nn.init.constant_(proj[0].bias, 0)
        self.aux_loss = cfg.MODEL.TRANSFORMER.AUX_LOSS

        # bezier center line proposal after the encoder
        # x_0, y_0, ... , x_3, y_3
        self.bezier_proposal_coord = MLP(self.d_model, self.d_model, self.landmark_class*(self.bezier_degree*2+2), 3)
        self.bezier_proposal_class = nn.Linear(self.d_model, self.landmark_class)
        # task specific heads after the decoder
        self.ctrl_point_coord = MLP(self.d_model, self.d_model, 2, 3)
        self.ctrl_point_class = nn.Linear(self.d_model, self.num_classes)  # text or non-text

        prior_prob = 0.01
        bias_value = -np.log((1 - prior_prob) / prior_prob)
        self.bezier_proposal_class.bias.data = torch.ones(self.landmark_class) * bias_value
        self.ctrl_point_class.bias.data = torch.ones(self.num_classes) * bias_value

        nn.init.constant_(self.bezier_proposal_coord.layers[-1].weight.data, 0)
        nn.init.constant_(self.bezier_proposal_coord.layers[-1].bias.data, 0)
        self.transformer.bezier_coord_embed = self.bezier_proposal_coord
        self.transformer.bezier_class_embed = self.bezier_proposal_class
        nn.init.constant_(self.ctrl_point_coord.layers[-1].weight.data, 0)
        nn.init.constant_(self.ctrl_point_coord.layers[-1].bias.data, 0)


        ######################################################################
        # shared prediction heads
        ######################################################################
        num_pred = self.num_decoder_layers
        self.ctrl_point_coord = nn.ModuleList(
            [self.ctrl_point_coord for _ in range(num_pred)]
        )
        self.ctrl_point_class = nn.ModuleList(
            [self.ctrl_point_class for _ in range(num_pred)]
        )
        for i in range(3):
            self.transformer.decoders[i].ctrl_point_coord = self.ctrl_point_coord
        self.to(self.device)

    def forward(self, images, depth, sam_feature):
        """ The forward expects a NestedTensor, which consists of:
               - samples.tensor: batched images, of shape [batch_size x 3 x H x W]
               - samples.mask: a binary mask of shape [batch_size x H x W], containing 1 on padded pixels
        """
        enc_outs, dec_outs, down_outs = self.backbone(images, depth, sam_feature)
        
        srcs = []
        for l, (enc_feat, dec_feat) in enumerate(zip(enc_outs[:-1], dec_outs)):
            srcs.append(self.input_proj[l](torch.cat([enc_feat, dec_feat], dim=1)))
        srcs.append(self.input_proj[l+1](enc_outs[-1]))
        pos = self.posembedding(srcs)


        # (n_inst, d_model) -> (n_inst, 1, d_model)
        global_token = self.global_token.weight.reshape(self.landmark_class, self.num_proposals, 1, self.d_model)
        # (n_inst x n_pts, d_model) -> (n_inst, n_pts, d_model)
        point_embed = self.point_embed.weight.reshape((self.landmark_class, self.num_proposals, self.num_points, self.d_model))
        point_embed = torch.cat([point_embed, global_token], dim=2)               # [B, Q, M, P, 256]

        (
            hs,
            init_reference,
            inter_references,
            enc_outputs_class,
            enc_outputs_coord_unact
        ) = self.transformer(srcs, pos, point_embed)
        hs, global_hs = torch.split(hs, hs.shape[4] - 1, dim=4)
        # hs: [L,B,M,Q,P,d]
        # global_hs: [L,B,M,Q,1,d]

        outputs_coords = []
        outputs_classes = []

        for lvl in range(hs.shape[0]):
            if lvl == 0:
                reference = init_reference
            else:
                reference = inter_references[lvl - 1]
            # hs shape: (bs, n_proposal, n_pts, d_model)
            reference = inverse_sigmoid(reference)                      # [B M Q P 2]
            outputs_class = self.ctrl_point_class[lvl](hs[lvl])         # [B M Q P 1]
            
            tmp = self.ctrl_point_coord[lvl](hs[lvl])
            if reference.shape[-1] == 2:
                tmp += reference
            else:
                raise NotImplementedError

            outputs_coord = tmp.sigmoid()                               # [B M Q 25 2]
            outputs_coords.append(outputs_coord)
            outputs_classes.append(outputs_class)

        outputs_classes = torch.stack(outputs_classes)
        outputs_coords = torch.stack(outputs_coords)
        # note that outputs_texts is a list but not tensor now

        out = {
            'pred_logits': outputs_classes[-1],
            'pred_ctrl_points': outputs_coords[-1],
            'segmentations': down_outs
        }

        if self.aux_loss:
            out['aux_outputs'] = self._set_aux_loss(
                outputs_classes,
                outputs_coords
            )

        enc_outputs_coord = enc_outputs_coord_unact.sigmoid()
        out['enc_outputs'] = {
            'pred_logits': enc_outputs_class,
            'pred_beziers': enc_outputs_coord
        }
        return out

    @torch.jit.unused
    def _set_aux_loss(self, outputs_classes, outputs_coords):
        return [
            {'pred_logits':a, 'pred_ctrl_points':c}
            for a, c in zip(outputs_classes[:-1],outputs_coords[:-1])
        ]