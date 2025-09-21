# ------------------------------------------------------------------------
# Deformable DETR
# Copyright (c) 2020 SenseTime. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Modified from DETR (https://github.com/facebookresearch/detr)
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
# ------------------------------------------------------------------------
import math
import copy
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.init import xavier_uniform_, constant_, uniform_, normal_
from adet.utils.misc import inverse_sigmoid
from .ms_deform_attn import MSDeformAttn
from scipy.special import comb as n_over_k
from adet.utils.curve_utils import upcast
from adet.modeling.model.utils import MLP, gen_point_pos_embed


class BezierTransfer:
    def __init__(self, num_points, bezier_degree):
        self.num_points = num_points
        self.bezier_degree = bezier_degree
        Mtk = lambda n, t, k: t ** k * (1 - t) ** (n - k) * n_over_k(n, k)
        BezierCoeff = lambda ts: [[Mtk(self.bezier_degree, t, k) for k in range(self.bezier_degree+1)] for t in ts]
        curve_token = torch.linspace(0, 1, num_points)
        self.bernstein_matrix = torch.tensor(BezierCoeff(curve_token), requires_grad=False)
        self.inv_bernstein_matrix = torch.pinverse(self.bernstein_matrix)

    def interpolate_bezier(self, reference_bezier):
        shape = reference_bezier.shape[:-1]
        shape += (-1, 2)
        reference_bezier = reference_bezier.view(shape)
        initial_reference_points = torch.matmul(
            upcast(self.bernstein_matrix.to(reference_bezier.device)),
            upcast(reference_bezier)
        )
        return initial_reference_points
    
    def fitting_bezier(self, reference_points):
        reference_bezier = torch.matmul(
            upcast(self.inv_bernstein_matrix.to(reference_points.device)),
            upcast(reference_points)
        )
        return reference_bezier.flatten(-2)
        

class DeformableTransformer(nn.Module):
    def __init__(
            self,
            temp=10000,
            d_model=256,
            nhead=8,
            num_encoder_layers=6,
            num_decoder_layers=6,
            dim_feedforward=1024,
            dropout=0.1,
            activation="relu",
            return_intermediate_dec=False,
            num_feature_levels=4,
            dec_n_points=4,
            enc_n_points=4,
            num_proposals=300,
            num_points=25,
            bezier_degree=4,
            landmark_class=3
    ):
        super().__init__()

        self.d_model = d_model
        self.nhead = nhead
        self.num_proposals = num_proposals
        
        encoder_layer = DeformableTransformerEncoderLayer(
                d_model,
                dim_feedforward,
                dropout,
                activation,
                4,
                nhead,
                enc_n_points
            )
        self.encoder = DeformableTransformerEncoder(encoder_layer, 6)
        decoders = []
        # self.feature_indices = [[3],[2,3,4],[1,5],[0,6]]
        self.feature_indices = [[3],[2,3],[1,2],[0,1]]
        for indices in self.feature_indices[1:]:
            level_num = len(indices)
            decoder_layer = DeformableCompositeTransformerDecoderLayer(
                d_model,
                dim_feedforward,
                dropout,
                activation,
                level_num,
                nhead,
                dec_n_points
            )
            decoders.append(DeformableCompositeTransformerDecoder(
                            temp, decoder_layer,2,return_intermediate_dec,d_model))
        
        self.decoders = nn.ModuleList(decoders)
        num_feature_levels = 4
        self.level_embed = nn.Parameter(
            torch.Tensor(num_feature_levels, d_model)
        )
        self.bezier_coord_embed = None
        self.bezier_class_embed = None
        self.enc_output = nn.Linear(d_model, d_model)
        self.enc_output_norm = nn.LayerNorm(d_model)
        self.num_points = num_points
        self.bezier_degree = bezier_degree
        self.bezier_point_num = 2*bezier_degree+2
        self.landmark_class = landmark_class

        Mtk = lambda n, t, k: t ** k * (1 - t) ** (n - k) * n_over_k(n, k)
        BezierCoeff = lambda ts: [[Mtk(self.bezier_degree, t, k) for k in range(self.bezier_degree+1)] for t in ts]
        curve_token = torch.linspace(0, 1, num_points)
        self.bernstein_matrix = torch.tensor(BezierCoeff(curve_token), requires_grad=False)

        self.bezier_transfer = BezierTransfer(num_points, bezier_degree)
        for i in range(3):
            self.decoders[i].bezier_transfer = self.bezier_transfer
        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        for m in self.modules():
            if isinstance(m, MSDeformAttn):
                m._reset_parameters()
        normal_(self.level_embed)

    def init_points_from_bezier_proposals(self, reference_bezier):
        bz = reference_bezier.shape[0]
        initial_reference_points = reference_bezier.view(bz, self.num_proposals*self.landmark_class, self.bezier_degree+1, 2)
        initial_reference_points = torch.matmul(
            upcast(self.bernstein_matrix.to(initial_reference_points.device)),
            upcast(initial_reference_points)
        )
        return initial_reference_points

    def gen_encoder_output_proposals(self, memory, spatial_shapes):
        N_, S_, C_ = memory.shape
        base_scale = 4.0
        proposals = []
        _cur = 0
        spatial_shapes = spatial_shapes[-1:]
        for lvl, (H_, W_) in enumerate(spatial_shapes):
            grid_y, grid_x = torch.meshgrid(torch.linspace(0, H_ - 1, H_, dtype=torch.float32, device=memory.device),
                                            torch.linspace(0, W_ - 1, W_, dtype=torch.float32, device=memory.device))
            grid = torch.cat([(grid_x.unsqueeze(-1)+0.5)/W_,
                              (grid_y.unsqueeze(-1)+0.5)/H_], -1)

            grid = grid.unsqueeze(0).expand(N_, -1, -1, -1)
            proposal = grid.repeat(1, 1, 1, self.bezier_degree+1)
            proposal = proposal.view(N_, -1, self.bezier_point_num)
            proposals.append(proposal)
            _cur += (H_ * W_)
        output_proposals = torch.cat(proposals, 1)
        # output_proposals_valid = ((output_proposals > 0.01) & (output_proposals < 0.99)).all(-1, keepdim=True)
        output_proposals = torch.log(output_proposals / (1 - output_proposals))
        # output_proposals = output_proposals.masked_fill(~output_proposals_valid, float('inf'))
        data_length = output_proposals.shape[1]
        output_memory = memory[:, -data_length:,:]
        # output_memory = output_memory.masked_fill(~output_proposals_valid, float(0))
        output_memory = self.enc_output_norm(self.enc_output(output_memory))
        return output_memory, output_proposals
    
    def get_flatten_data(self, srcs, pos_embeds):
        src_flatten = []
        lvl_pos_embed_flatten = []
        spatial_shapes = []
        for lvl, (src, pos_embed) in enumerate(zip(srcs, pos_embeds)):
            bs, c, h, w = src.shape
            spatial_shape = (h, w)
            spatial_shapes.append(spatial_shape)
            src = src.flatten(2).transpose(1, 2)
            pos_embed = pos_embed.flatten(2).transpose(1, 2)
            lvl_pos_embed = pos_embed + self.level_embed[lvl].view(1, 1, -1)
            lvl_pos_embed_flatten.append(lvl_pos_embed)
            src_flatten.append(src)
        src_flatten = torch.cat(src_flatten, 1)
        lvl_pos_embed_flatten = torch.cat(lvl_pos_embed_flatten, 1)
        spatial_shapes = torch.as_tensor(spatial_shapes, dtype=torch.long, device=src_flatten.device)
        level_start_index = torch.cat((spatial_shapes.new_zeros((1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))
        return src_flatten,spatial_shapes,level_start_index,lvl_pos_embed_flatten
    
    def get_level_memory(self, memory, spatial_shapes, indices):
        length = lambda idx: spatial_shapes[:idx].prod(dim=1).sum()
        memorys = []
        spt_shps = []
        for idx in indices:
            memorys.append(memory[:, length(idx): length(idx+1), :])
            spt_shps.append(spatial_shapes[idx])
        memorys = torch.cat(memorys, 1)
        spt_shps = torch.stack(spt_shps, 0)
        level_start_index = torch.cat((spt_shps.new_zeros((1,)), spt_shps.prod(1).cumsum(0)[:-1]))
        return memorys, spt_shps, level_start_index
        
            
    
    def generate_bezier(self, memorys, spatial_shapes, indices):
        memory, spt_shps, level_start_index = self.get_level_memory(memorys, spatial_shapes, indices)

        bs, _, c = memory.shape
        output_memory, output_proposals = self.gen_encoder_output_proposals(memory, spt_shps)
        enc_outputs_class = self.bezier_class_embed(output_memory)                          # [B 256 M]
        B, p, M = enc_outputs_class.shape
        enc_outputs_coord_unact = self.bezier_coord_embed(output_memory).reshape(B, p, M, -1) + output_proposals[:,:,None,:] # [B 256 M D*2]
        
        enc_outputs_coord_unact = enc_outputs_coord_unact.transpose(1,2)                            # [B M 256 D*2]
        enc_outputs_class = enc_outputs_class.transpose(1,2)                                        # [B M 256]
        # select top-k curves
        topk = self.num_proposals
        # topk = 10
        
        topk_proposals = torch.topk(enc_outputs_class, topk, dim=2)[1]                              # [B, M, Q]
        topk_coords_unact = torch.gather(                                                           # [B, M, Q, D*2]
            enc_outputs_coord_unact,                                                    
            2,
            topk_proposals.unsqueeze(-1).repeat(1, 1, 1, self.bezier_point_num)
        )
        topk_coords_unact = topk_coords_unact.detach()
        reference_points = topk_coords_unact.sigmoid()                                  # [B, M*Q, D*2]
        reference_points = self.bezier_transfer.interpolate_bezier(reference_points)    # [B, M*Q, P, 2]
        reference_points = reference_points.reshape(bs, self.landmark_class, self.num_proposals,  self.num_points, 2) # [B, M, Q, P, 2]
        return reference_points, enc_outputs_class, enc_outputs_coord_unact
    
    def refine_layer(self, layer_id, memorys, spatial_shapes, indices, query_embed, reference_points):
        memory, spt_shps, level_start_index = self.get_level_memory(memorys, spatial_shapes, indices)
        hs, inter_references, stack_hs, stack_reference = self.decoders[layer_id](
            query_embed,
            reference_points,
            memory,
            spt_shps,
            level_start_index,
            query_pos=None
        )
        return hs, inter_references, stack_hs, stack_reference
        
    def forward(self, srcs, pos_embeds, query_embed):
        # transform encoder
        src_flatten,spatial_shapes,level_start_index,lvl_pos_embed_flatten = self.get_flatten_data(srcs, pos_embeds)
        memory = self.encoder(src_flatten,spatial_shapes,level_start_index,lvl_pos_embed_flatten)
        # init reference
        indices = self.feature_indices[0]
        init_reference_points, enc_outputs_class, enc_outputs_coord_unact = self.generate_bezier(memory, spatial_shapes, indices)
        # layer1
        global_reference_points = init_reference_points[:, :, :, self.num_points//2, :].unsqueeze(dim=3)
        reference_points = torch.cat([init_reference_points, global_reference_points], dim=3)
        bs, _, _ = enc_outputs_class.shape
        query_embed = query_embed.unsqueeze(0).expand(bs, -1, -1, -1, -1)                  # [B, M, Q, P, 2]
        indices = self.feature_indices[1]
        hs, inter_references, stack_hs1, stack_reference1 = self.refine_layer(0, memory, spatial_shapes, indices, query_embed, reference_points)
        # layer2
        indices = self.feature_indices[2]
        hs, inter_references, stack_hs2, stack_reference2 = self.refine_layer(1, memory, spatial_shapes, indices, hs, inter_references)
        # layer3
        indices = self.feature_indices[3]
        hs, inter_references, stack_hs3, stack_reference3 = self.refine_layer(2, memory, spatial_shapes, indices, hs, inter_references)
        stack_hs = torch.cat([stack_hs1,stack_hs2,stack_hs3])
        stack_reference = torch.cat([stack_reference1,stack_reference2,stack_reference3])
        return (stack_hs, init_reference_points, stack_reference, enc_outputs_class, enc_outputs_coord_unact)
        
        
    def _forward(self, srcs, pos_embeds, query_embed):
        src_flatten = []
        lvl_pos_embed_flatten = []
        spatial_shapes = []
        for lvl, (src, pos_embed) in enumerate(zip(srcs, pos_embeds)):
            bs, c, h, w = src.shape
            spatial_shape = (h, w)
            spatial_shapes.append(spatial_shape)
            src = src.flatten(2).transpose(1, 2)
            pos_embed = pos_embed.flatten(2).transpose(1, 2)
            lvl_pos_embed = pos_embed + self.level_embed[lvl].view(1, 1, -1)
            lvl_pos_embed_flatten.append(lvl_pos_embed)
            src_flatten.append(src)
        src_flatten = torch.cat(src_flatten, 1)
        lvl_pos_embed_flatten = torch.cat(lvl_pos_embed_flatten, 1)
        spatial_shapes = torch.as_tensor(spatial_shapes, dtype=torch.long, device=src_flatten.device)
        level_start_index = torch.cat((spatial_shapes.new_zeros((1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))

        memory = self.encoder(
            src_flatten,
            spatial_shapes,
            level_start_index,
            lvl_pos_embed_flatten
        )

        bs, _, c = memory.shape
        output_memory, output_proposals = self.gen_encoder_output_proposals(memory, spatial_shapes)
        enc_outputs_class = self.bezier_class_embed(output_memory)                          # [B 256 M]
        B, p, M = enc_outputs_class.shape
        enc_outputs_coord_unact = self.bezier_coord_embed(output_memory).reshape(B, p, M, -1) + output_proposals[:,:,None,:] # [B 256 M D*2]
        
        enc_outputs_coord_unact = enc_outputs_coord_unact.transpose(1,2)                            # [B M 256 D*2]
        enc_outputs_class = enc_outputs_class.transpose(1,2)                                        # [B M 256]
        # select top-k curves
        topk = self.num_proposals
        # topk = 10
        
        topk_proposals = torch.topk(enc_outputs_class, topk, dim=2)[1]                              # [B, M, Q]
        topk_coords_unact = torch.gather(                                                           # [B, M, Q, D*2]
            enc_outputs_coord_unact,                                                    
            2,
            topk_proposals.unsqueeze(-1).repeat(1, 1, 1, self.bezier_point_num)
        )
        topk_coords_unact = topk_coords_unact.detach()
        reference_points = topk_coords_unact.sigmoid()                                  # [B, M*Q, D*2]
        reference_points = self.bezier_transfer.interpolate_bezier(reference_points)    # [B, M*Q, P, 2]
        reference_points = reference_points.reshape(bs, self.landmark_class, self.num_proposals,  self.num_points, 2) # [B, M, Q, P, 2]
        init_reference_out = reference_points
        
        language_reference_points = reference_points[:, :, :, self.num_points//2, :].unsqueeze(dim=3)
        reference_points = torch.cat([reference_points, language_reference_points], dim=3)

        query_embed = query_embed.unsqueeze(0).expand(bs, -1, -1, -1, -1)                  # [B, M, Q, P, 2]

        hs, inter_references = self.decoder(
            query_embed,
            reference_points,
            memory,
            spatial_shapes,
            level_start_index,
            query_pos=None
        )
        inter_references_out = inter_references
        return (hs, init_reference_out, inter_references_out, enc_outputs_class, enc_outputs_coord_unact)


class DeformableTransformerEncoderLayer(nn.Module):
    def __init__(
            self,
            d_model=256,
            d_ffn=1024,
            dropout=0.1,
            activation="relu",
            n_levels=4,
            n_heads=8,
            n_points=4
    ):
        super().__init__()

        # self attention
        self.self_attn = MSDeformAttn(d_model, n_levels, n_heads, n_points)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # ffn
        self.linear1 = nn.Linear(d_model, d_ffn)
        self.activation = _get_activation_fn(activation)
        self.dropout2 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.dropout3 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

    @staticmethod
    def with_pos_embed(tensor, pos):
        return tensor if pos is None else tensor + pos

    def forward_ffn(self, src):
        src2 = self.linear2(self.dropout2(self.activation(self.linear1(src))))
        src = src + self.dropout3(src2)
        src = self.norm2(src)
        return src

    def forward(
            self,
            src,
            pos,
            reference_points,
            spatial_shapes,
            level_start_index,
            padding_mask=None
    ):
        # self attention
        src2 = self.self_attn(
            self.with_pos_embed(src, pos),
            reference_points,
            src,
            spatial_shapes,
            level_start_index,
            padding_mask
        )
        src = src + self.dropout1(src2)
        src = self.norm1(src)

        # ffn
        src = self.forward_ffn(src)

        return src


class DeformableTransformerEncoder(nn.Module):
    def __init__(self, encoder_layer, num_layers):
        super().__init__()
        self.layers = _get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers

    @staticmethod
    def get_reference_points(spatial_shapes, device):
        reference_points_list = []
        for lvl, (H_, W_) in enumerate(spatial_shapes):

            ref_y, ref_x = torch.meshgrid(torch.linspace(0.5, H_ - 0.5, H_, dtype=torch.float32, device=device),
                                          torch.linspace(0.5, W_ - 0.5, W_, dtype=torch.float32, device=device))
            ref_y = ref_y.reshape(-1)[None] * H_
            ref_x = ref_x.reshape(-1)[None] * W_
            ref = torch.stack((ref_x, ref_y), -1)
            reference_points_list.append(ref)
        reference_points = torch.cat(reference_points_list, 1)
        reference_points = reference_points[:, :, None]
        return reference_points

    def forward(
            self,
            src,
            spatial_shapes,
            level_start_index,
            pos=None,
            padding_mask=None
    ):
        output = src
        reference_points = self.get_reference_points(spatial_shapes, device=src.device)
        for _, layer in enumerate(self.layers):
            output = layer(
                output,
                pos,
                reference_points,
                spatial_shapes,
                level_start_index,
                padding_mask
            )

        return output


class DeformableCompositeTransformerDecoderLayer(nn.Module):
    def __init__(
            self,
            d_model=256,
            d_ffn=1024,
            dropout=0.1,
            activation="relu",
            n_levels=4,
            n_heads=8,
            n_points=4
    ):
        super().__init__()

        # self attention (intra)
        self.attn_intra = nn.MultiheadAttention(d_model, n_heads, dropout=dropout)
        self.norm_intra = nn.LayerNorm(d_model)
        self.dropout_intra = nn.Dropout(dropout)

        # self attention (inter)
        self.attn_inter = nn.MultiheadAttention(d_model, n_heads, dropout=dropout)
        self.dropout_inter = nn.Dropout(dropout)
        self.norm_inter = nn.LayerNorm(d_model)

        # cross attention
        self.attn_cross = MSDeformAttn(d_model, n_levels, n_heads, n_points)
        self.dropout_cross = nn.Dropout(dropout)
        self.norm_cross = nn.LayerNorm(d_model)

        # ffn
        self.linear1 = nn.Linear(d_model, d_ffn)
        self.activation = _get_activation_fn(activation)
        self.dropout3 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.dropout4 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)

    @staticmethod
    def with_pos_embed(tensor, pos):
        return tensor if pos is None else tensor + pos

    def forward_ffn(self, tgt):
        tgt2 = self.linear2(self.dropout3(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout4(tgt2)
        tgt = self.norm3(tgt)
        return tgt

    def forward(
            self,
            tgt,
            query_pos,
            reference_points,
            src,
            src_spatial_shapes,
            level_start_index,
            src_padding_mask=None
    ):
        # cross attention
        if len(reference_points.shape) == 5:
            reference_points_loc = reference_points[:, :, :, None, :, :].repeat(1, 1, 1, tgt.shape[3], 1, 1)
        else:
            assert reference_points.shape[3] == tgt.shape[3]
            reference_points_loc = reference_points

        tgt2 = self.attn_cross(
            self.with_pos_embed(tgt, query_pos).flatten(1, 3),
            reference_points_loc.flatten(1, 3),
            src,
            src_spatial_shapes,
            level_start_index,
            src_padding_mask
        ).reshape(tgt.shape)
        tgt = tgt + self.dropout_cross(tgt2)
        tgt = self.norm_cross(tgt)

                
        # across points in a curve
        q = k = self.with_pos_embed(tgt, query_pos)     # [B,M,Q,P,d]
        attn_mask = torch.zeros((tgt.shape[3], tgt.shape[3]), dtype=torch.bool, device=tgt.device)
        attn_mask[:, -1] = True
        tgt2 = self.attn_intra(
            q.flatten(0, 2).transpose(0, 1),
            k.flatten(0, 2).transpose(0, 1),
            tgt.flatten(0, 2).transpose(0, 1),
            attn_mask=attn_mask
        )[0].transpose(0, 1).reshape(q.shape)
        tgt = tgt + self.dropout_intra(tgt2)
        tgt = self.norm_intra(tgt)

        # across curves
        q = k = tgt = torch.swapdims(tgt, 2, 3) 
        tgt2 = self.attn_inter(
            q.flatten(0, 2).transpose(0, 1),
            k.flatten(0, 2).transpose(0, 1),
            tgt.flatten(0, 2).transpose(0, 1)
        )[0].transpose(0, 1).reshape(q.shape)
        tgt = tgt + self.dropout_inter(tgt2)
        tgt = torch.swapdims(self.norm_inter(tgt), 2, 3)

        # ffn
        tgt = self.forward_ffn(tgt)

        return tgt


class DeformableCompositeTransformerDecoder(nn.Module):
    def __init__(
            self,
            temp,
            decoder_layer,
            num_layers,
            return_intermediate=False,
            d_model=256
    ):
        super().__init__()

        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.return_intermediate = return_intermediate
        self.ctrl_point_coord = None
        self.ref_point_head = MLP(d_model, d_model, d_model, 2)
        self.temp = temp
        self.d_model = d_model
        self.bezier_transfer = None
        
    def forward(
            self,
            tgt,
            reference_points,
            src,
            src_spatial_shapes,
            src_level_start_index,
            query_pos=None,
            src_padding_mask=None
    ):
        output = tgt  # query_embed: [B, M, Q, P, 256]
        assert query_pos is None and reference_points.shape[-1] == 2

        intermediate = []
        intermediate_reference_points = []

        for lid, layer in enumerate(self.layers):
            assert reference_points.shape[-1] == 2
            reference_points_input = reference_points[:, :, :, :, None]     # [B,M,Q,P,1,2]

            query_pos = gen_point_pos_embed(reference_points_input[:, :, :, :, 0, :], self.d_model, self.temp)
            query_pos = self.ref_point_head(query_pos)  # [B,M,Q,P,d]

            output = layer(output, query_pos, reference_points_input, src,
                           src_spatial_shapes, src_level_start_index, src_padding_mask)             # [B,M,Q,P,d]

            if self.ctrl_point_coord is not None:
                tmp = self.ctrl_point_coord[lid](output[:, :, :, :-1, :])
                new_reference_points = tmp + inverse_sigmoid(reference_points[:, :, :, :-1, :])
                new_reference_points = new_reference_points.sigmoid()
                
                bezier_points = self.bezier_transfer.fitting_bezier(new_reference_points)
                new_reference_points = self.bezier_transfer.interpolate_bezier(bezier_points)
                
                reference_points = new_reference_points.detach()
                language_reference_points = reference_points[:, :, :, reference_points.shape[3]//2, :].unsqueeze(dim=3)
                reference_points = torch.cat([reference_points, language_reference_points], dim=3)

            if self.return_intermediate:
                intermediate.append(output)
                intermediate_reference_points.append(reference_points[:, :, :, :-1, :])

        if self.return_intermediate:
            return output, reference_points, torch.stack(intermediate), torch.stack(intermediate_reference_points)

        return output, reference_points


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


def _get_activation_fn(activation):
    """Return an activation function given a string"""
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(F"activation should be relu/gelu, not {activation}.")
