import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
import torch.nn.functional as F
from adet.utils.curve_utils import BezierSampler


class CtrlPointHungarianMatcher(nn.Module):
    def __init__(
            self,
            class_weight: float = 1,
            coord_weight: float = 1,
            text_weight: float = 1,
            language_weight: float = 1,
            text_penalty: float = 20.0,
            focal_alpha: float = 0.25,
            focal_gamma: float = 2.0
    ):
        super().__init__()
        self.class_weight = class_weight
        self.coord_weight = coord_weight
        self.text_weight = text_weight
        self.lan_weight = language_weight
        self.alpha = focal_alpha
        self.gamma = focal_gamma
        self.text_penalty = text_penalty
        assert class_weight != 0 or coord_weight != 0, "all costs cant be 0"

    def forward(self, outputs, targets):
        # all_targets: B M C
        with torch.no_grad():
            bs, lms, num_queries = outputs["pred_logits"].shape[:3]
            sizes = [len(target["ctrl_points"]) for target in targets] # seq: BMC
            
            # instance class cost
            out_prob = outputs["pred_logits"].flatten(0, 2).sigmoid()                    # [BMQ,P,1]
            neg_cost_class = (1 - self.alpha) * (out_prob ** self.gamma) * \
                            (-(1 - out_prob + 1e-8).log())
            pos_cost_class = self.alpha * \
                            ((1 - out_prob) ** self.gamma) * (-(out_prob + 1e-8).log())
            cost_class = (pos_cost_class[..., 0] - neg_cost_class[..., 0]).mean(-1, keepdims=True) # [BMQ]

            # curve points class
            # curve points of the text center line: (B, M, Q, P, 2) --> (BMQ, P2)
            out_pts = outputs["pred_ctrl_points"].flatten(0, 2).flatten(-2)
            # [B M C P 2] -> [BMC, P2]
            tgt_pts = torch.cat([target["curve_points"] for target in targets], 0).flatten(-2)
            cost_kpts = torch.cdist(out_pts, tgt_pts, p=1)  # (BMQ, BMC)
            
            C = self.class_weight * cost_class + self.coord_weight * cost_kpts
            C = C.view(bs, lms, num_queries, -1).cpu()
            best_match_curve_idx = torch.argmin(C, -1)
            indices = [linear_sum_assignment(c[i//lms][i%lms]) for i, c in enumerate(C.split(sizes, -1))]

            indices = [
                (torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64)) for i, j in indices
            ]
            batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
            src_idx = torch.cat([src for (src, _) in indices])
            return indices, (batch_idx, src_idx), best_match_curve_idx


class BezierHungarianMatcher(nn.Module):
    def __init__(
            self,
            class_weight: float = 1,
            coord_weight: float = 1,
            num_sample_points: int = 100,
            focal_alpha: float = 0.25,
            focal_gamma: float = 2.0
    ):
        """Creates the matcher
        Params:
            class_weight: This is the relative weight of the classification error in the matching cost
            coord_weight: not the control points of bezier curve but the sampled points on curve,
            refer to "https://github.com/voldemortX/pytorch-auto-drive"
        """
        super().__init__()
        self.class_weight = class_weight
        self.coord_weight = coord_weight
        self.num_sample_points = num_sample_points
        self.alpha = focal_alpha
        self.gamma = focal_gamma
        assert class_weight != 0 or coord_weight != 0, "all costs cant be 0"
        self.bezier_sampler = BezierSampler(num_sample_points=num_sample_points)

    def forward0(self, outputs, targets):
        with torch.no_grad():
            B, M, Q = outputs["pred_logits"].shape
            
            pred_logits = outputs["pred_logits"].permute(0,2,1).flatten()             # (B*M*Q)
            pred_beziers = outputs["pred_beziers"].repeat(M, 1, 1)
            bs, num_queries = pred_logits.shape[:2]

            out_prob = pred_logits.sigmoid()
            out_beziers = pred_beziers.flatten(0, 1).view(bs*num_queries, -1, 2)  # (batch_size * num_queries, 6, 2)

            tgt_beziers = torch.cat([v["beziers"] for v in targets])

            # Compute the classification cost.
            neg_cost_class = (1 - self.alpha) * (out_prob ** self.gamma) * \
                             (-(1 - out_prob + 1e-8).log())
            pos_cost_class = self.alpha * \
                             ((1 - out_prob) ** self.gamma) * (-(out_prob + 1e-8).log())
            cost_class = pos_cost_class[:] - neg_cost_class[:]


            # Compute the L1 cost betweeen sampled points on Bezier curve
            cost_coord = torch.cdist(
                (self.bezier_sampler.get_sample_points(out_beziers)).flatten(start_dim=-2),
                (self.bezier_sampler.get_sample_points(tgt_beziers)).flatten(start_dim=-2),
                p=1
            )


            C = self.class_weight * cost_class + self.coord_weight * cost_coord
            C = C.view(bs, num_queries, -1).cpu()

            sizes = [len(v["beziers"]) for v in targets]
            indices = [
                linear_sum_assignment(c[i]) for i, c in enumerate(C.split(sizes, -1))
            ]

            return [(torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64)) for i, j in indices]


    def forward(self, outputs, targets):
        # all_targets: B M C
        with torch.no_grad():
            bs, lms, num_queries = outputs["pred_logits"].shape[:3]
            sizes = [len(target["ctrl_points"]) for target in targets] # seq: BMC
            
            # instance class cost
            out_prob = outputs["pred_logits"].flatten(0, 2).sigmoid()                    # [BMQ]
            neg_cost_class = (1 - self.alpha) * (out_prob ** self.gamma) * \
                            (-(1 - out_prob + 1e-8).log())
            pos_cost_class = self.alpha * \
                            ((1 - out_prob) ** self.gamma) * (-(out_prob + 1e-8).log())
            cost_class = (pos_cost_class - neg_cost_class)[:,None] # [BMQ,1]

            # curve points class
            # curve points of the text center line: (B, M, Q, D*2) --> (BMQ,D2)
            out_pts = outputs["pred_beziers"].flatten(0, 2)
            # [B M C D 2] -> [BMC, D2]
            tgt_pts = torch.cat([target["ctrl_points"] for target in targets], 0).flatten(-2)
            cost_kpts = torch.cdist(out_pts, tgt_pts, p=1)  # (BMQ, BMC)
            
            C = self.class_weight * cost_class + self.coord_weight * cost_kpts
            C = C.view(bs, lms, num_queries, -1)                                 # [B, M, Q, BMC]
            
            best_match_curve_idx = [torch.argmin(c[i//lms][i%lms],-1) if c.numel()>0 else None for i, c in enumerate(C.split(sizes, -1))]     # [BM,Q]~[0,C-1]
            C = C.cpu()
            indices = [linear_sum_assignment(c[i//lms][i%lms]) for i, c in enumerate(C.split(sizes, -1))]

            indices = [
                (torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64)) for i, j in indices
            ]
            batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
            src_idx = torch.cat([src for (src, _) in indices])
            return indices, (batch_idx, src_idx), best_match_curve_idx


def build_matcher(cfg):
    cfg = cfg.MODEL.TRANSFORMER.LOSS
    return BezierHungarianMatcher(class_weight=cfg.BEZIER_CLASS_WEIGHT,
                                  coord_weight=cfg.BEZIER_COORD_WEIGHT,
                                  num_sample_points=cfg.BEZIER_SAMPLE_POINTS,
                                  focal_alpha=cfg.FOCAL_ALPHA,
                                  focal_gamma=cfg.FOCAL_GAMMA), \
           CtrlPointHungarianMatcher(class_weight=cfg.POINT_CLASS_WEIGHT,
                                     coord_weight=cfg.POINT_COORD_WEIGHT,
                                     text_weight=cfg.POINT_TEXT_WEIGHT,
                                     language_weight=cfg.LANGUAGE_WEIGHT,
                                     text_penalty=cfg.TEXT_PENALTY,
                                     focal_alpha=cfg.FOCAL_ALPHA,
                                     focal_gamma=cfg.FOCAL_GAMMA)