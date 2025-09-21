import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import os
from adet.modeling.model.losses import SetCriterion
from adet.modeling.model.matcher import build_matcher
from adet.modeling.model.detection_transformer import DETECTION_TRANSFORMER
from adet.utils.curve_utils import BezierSampler



def detector_postprocess(results, output_height, output_width, min_size=None, max_size=None):
    """
    scale align
    """
    if min_size and max_size:
        # to eliminate the padding influence for ViTAE backbone results
        size = min_size * 1.0
        scale_img_size = min_size / min(output_width, output_height)
        if output_height < output_width:
            newh, neww = size, scale_img_size * output_width
        else:
            newh, neww = scale_img_size * output_height, size
        if max(newh, neww) > max_size:
            scale = max_size * 1.0 / max(newh, neww)
            newh = newh * scale
            neww = neww * scale
        neww = int(neww + 0.5)
        newh = int(newh + 0.5)
        scale_x, scale_y = (output_width / neww, output_height / newh)
    else:
        scale_x, scale_y = (output_width / results.image_size[1], output_height / results.image_size[0])

    # scale points
    if results.has("ctrl_points"):
        ctrl_points = results.ctrl_points
        ctrl_points[:, 0::2] *= scale_x
        ctrl_points[:, 1::2] *= scale_y

    if results.has("bd") and not isinstance(results.bd, list):
        bd = results.bd
        bd[..., 0::2] *= scale_x
        bd[..., 1::2] *= scale_y

    return results


class TransformerPureDetector(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.device = torch.device(cfg.MODEL.DEVICE)
        N_steps = cfg.MODEL.TRANSFORMER.HIDDEN_DIM // 2
        self.test_score_threshold = cfg.MODEL.TRANSFORMER.INFERENCE_TH_TEST
        self.min_size_test = None
        self.max_size_test = None
        if cfg.MODEL.BACKBONE.NAME == "build_vitaev2_backbone":
            self.min_size_test = cfg.INPUT.MIN_SIZE_TEST
            self.max_size_test = cfg.INPUT.MAX_SIZE_TEST

        # d2_backbone = ResNet50(
        #         pretrained_on_imagenet=True,
        #         input_channels=3
        # )
        # backbone = nn.Sequential(
        #     d2_backbone,
        #     PositionalEncoding2D(N_steps, cfg.MODEL.TRANSFORMER.TEMPERATURE, normalize=True)
        # )
        # backbone.num_channels = d2_backbone.num_channels
        self.detection_transformer = DETECTION_TRANSFORMER(cfg)
        bezier_matcher, point_matcher = build_matcher(cfg)

        loss_cfg = cfg.MODEL.TRANSFORMER.LOSS
        weight_dict = {
            "loss_ce": loss_cfg.POINT_CLASS_WEIGHT,
            "loss_ctrl_points": loss_cfg.POINT_COORD_WEIGHT,
        }

        enc_weight_dict = {
            "loss_bezier": loss_cfg.BEZIER_COORD_WEIGHT,
            "loss_ce": loss_cfg.BEZIER_CLASS_WEIGHT
        }

        if loss_cfg.AUX_LOSS:
            aux_weight_dict = {}
            # decoder aux loss
            for i in range(cfg.MODEL.TRANSFORMER.DEC_LAYERS - 1):
                aux_weight_dict.update(
                    {k + f'_{i}': v for k, v in weight_dict.items()}
                )
            # encoder aux loss
            aux_weight_dict.update(
                {k + f'_enc': v for k, v in enc_weight_dict.items()}
            )
            weight_dict.update(aux_weight_dict)

        enc_losses = ["labels_enc", "beziers", 'labels_pos']
        dec_losses = ["labels_dec", "curve_points"]

        self.criterion = SetCriterion(
            self.detection_transformer.num_classes,
            bezier_matcher,
            point_matcher,
            weight_dict,
            enc_losses,
            cfg.MODEL.TRANSFORMER.LOSS.BEZIER_SAMPLE_POINTS,
            dec_losses,
            cfg.MODEL.TRANSFORMER.LOSS.TEXT_PENALTY,
            focal_alpha=loss_cfg.FOCAL_ALPHA,
            focal_gamma=loss_cfg.FOCAL_GAMMA
        )

        pixel_mean = torch.Tensor(cfg.MODEL.PIXEL_MEAN).to(self.device).view(3, 1, 1)
        pixel_std = torch.Tensor(cfg.MODEL.PIXEL_STD).to(self.device).view(3, 1, 1)
        self.normalizer = lambda x: (x - pixel_mean) / pixel_std
        self.to(self.device)
        self.bezier_sampler = BezierSampler(num_sample_points=25)

    def preprocess_image(self, batched_inputs):
        """
        Normalize, pad and batch the input images.
        """
        images = self.normalizer(batched_inputs.to(self.device))
        return images

    def forward(self, batched_data, save_path=None, return_loss=False):
        img, depth, sam_feature, targets, info = batched_data
        # batched_inputs, targets, info = batched_data
        images = self.preprocess_image(img)
        
        output = self.detection_transformer(images, depth, sam_feature)
        
        results = self.inference(
            output,
            targets,
            info
        )
        if return_loss:
            self.draw_points(results, info)#, 'test')
            loss_dict = self.criterion(output, targets)
            weight_dict = self.criterion.weight_dict
            for k in loss_dict.keys():
                if k in weight_dict:
                    loss_dict[k] *= weight_dict[k]
            return loss_dict
        else:
            # cd = [r['chamfer'] for lm in results for r in lm ]
            # bcd = [r['bezier_chamfer'] for lm in results for r in lm ]
            self.draw_points(results, info, save_path)
            return results

    def inference(
            self,
            output,
            targets,
            infos
    ):
        ctrl_point_cls = output["pred_logits"]                  # [B, M, Q, P, 1]
        ctrl_point_coord = output["pred_ctrl_points"]           # [B, M, Q, P, 2]
        enc_output = output['enc_outputs']
        pred_beziers = enc_output['pred_beziers']
        bezier_logits = enc_output['pred_logits'].sigmoid()
        
        
        results = []
        scores = ctrl_point_cls[...,0].mean(-1).sigmoid()
        with torch.no_grad():
            for scores_lm, ctrl_point_lm, beziers_lm, bezier_logits_lm, target_lm, image_info in \
                    zip(scores, ctrl_point_coord, pred_beziers, bezier_logits, targets, infos):
                lm_result = []
                for scores_img, ctrl_point_img, bezier_img, beziers, target in (
                        zip(scores_lm, ctrl_point_lm, bezier_logits_lm, beziers_lm, target_lm)):
                    result = {}
                    image_size = image_info['img_size']
                    target_curve_points = target['curve_points'].clone()                   # [C*P, 2]
                    target_curve_points[..., 0] *= image_size[1]
                    target_curve_points[..., 1] *= image_size[0]
                    
                    selector = scores_img >= self.test_score_threshold
                    scores_img = scores_img[selector]
                    result['scores'] = scores_img

                    ctrl_point = ctrl_point_img[selector].clone()                       # [q, P, 2]
                    ctrl_point[..., 0] *= image_size[1]
                    ctrl_point[..., 1] *= image_size[0]
                    result['ctrl_points'] = ctrl_point
                    
                    pred_ctrl_point_img = ctrl_point_img[selector].clone()                       # [q, P, 2]
                    pred_ctrl_point_img *= 1024
                    result['ctrl_points_1024'] = pred_ctrl_point_img
                    
                    if ctrl_point.numel()>0 and target_curve_points.numel()>0:
                        cd = chamfer_distance(ctrl_point, target_curve_points).item()
                    elif ctrl_point.numel()==0 and target_curve_points.numel()==0:
                        cd = 0
                    else:
                        cd = np.inf
                    result['chamfer'] = cd
                    
                    
                    selector = bezier_img >= self.test_score_threshold              
                    # selector = bezier_img >= 0.2
                    bezier_img = bezier_img[selector]
                    result['bezier_scores'] = bezier_img

                    bezier_point_img = beziers[selector]                                        # [q, D*2]
                    q, D2 = bezier_point_img.shape
                    bezier_point_img = self.bezier_sampler.get_sample_points(bezier_point_img.reshape(q, D2//2, 2))
                    bezier_point_img[..., 0] *= image_size[1]
                    bezier_point_img[..., 1] *= image_size[0]
                    result['bezier_ctrl_points'] = bezier_point_img
                    
                    if bezier_point_img.numel()>0 and target_curve_points.numel()>0:
                        cd = chamfer_distance(bezier_point_img, target_curve_points).item()
                    elif bezier_point_img.numel()==0 and target_curve_points.numel()==0:
                        cd = 0
                    else:
                        cd = np.inf
                    result['bezier_chamfer'] = cd
                    
                    
                    lm_result.append(result)
                results.append(lm_result)
        return results
    
    
    def draw_points(self, results, infos, save_path=None):
        if save_path is None: return
        os.makedirs(save_path, exist_ok=True)
        for info, result in zip(infos, results):
            image_path = info['image_path']
            # image_path = os.path.join('/mnt/iMVR/liqian/D2GPLand/data/Val/masks_gt', info['item_name']+'.png')
            image = cv2.imread(image_path)
            save_name = os.path.join(save_path, info['item_name']+'.png')
            colors = [[0,100,0],[100,0,0],[0,0,100]]
            for lm,c in zip(result, colors):
                curve_points = lm['ctrl_points'].cpu().numpy()
                for cp in curve_points:
                    for i, p in enumerate(cp):
                        image = cv2.drawMarker(image, np.array(p,'int'), c, markerType=0, markerSize=30, thickness=3)
                        
                bezier_points = lm['bezier_ctrl_points'].cpu().numpy()
                bezier_score = lm['bezier_scores'].cpu().numpy()
                for bp, bs in zip(bezier_points, bezier_score):
                    for i, p in enumerate(bp):
                        image = cv2.drawMarker(image, np.array(p,'int'), (np.array(c)*2.55*(bs+0.5)).clip(0,255).astype('int').tolist(), markerType=4, markerSize=30, thickness=3)
            cv2.imwrite(save_name, image)

def chamfer_distance(points1, points2):
    dist = torch.cdist(points1.flatten(0,1), points2.flatten(0,1))
    dist1, _ = torch.min(dist, 1)
    dist2, _ = torch.min(dist, 0)
    return (dist1.mean(-1) + dist2.mean(-1)) / 2
    
    
if __name__ == '__main__':
    from utils.config_utils import load_config
    from utils.bezier_dataset import BezierDataset
    from torch.utils.data import DataLoader
    
    def collate_fun(batch):
        images = torch.stack([b[0] for b in batch],0)
        targets = [b[1] for b in batch]
        infos = [b[2] for b in batch]
        return images, targets, infos
    
    
    cfg = load_config('configs/config.yaml')
    model = TransformerPureDetector(cfg)
    # model.eval()
    
    dataset = BezierDataset('/mnt/iMVR/liqian/D2GPLand/data/Val')
    test_loader = DataLoader(dataset, batch_size=2, shuffle=False,collate_fn=collate_fun)
    data = next(iter(test_loader))
    out = model(data)
    print(out)
    