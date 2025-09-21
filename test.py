import argparse
import os
import torch
import cv2
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

from utils.bezier_dataset import BezierDataset, collate_fun
from adet.modeling.bezier_detection import TransformerPureDetector
from utils.config_utils import load_config


def main(args):
    device = 'cuda:0'
    val_dataset = BezierDataset(os.path.join(args.data_path, 'Test'), device=device)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, collate_fn=collate_fun)
    
    cfg = load_config(args.config)

    model = TransformerPureDetector(cfg).to(device)
    if args.model_path:
        model_checkpoint = torch.load(args.model_path)
        model.load_state_dict(model_checkpoint['model'])

    model.train()
    with torch.no_grad():
        pbar = tqdm(val_loader)
        ious = []
        dices = []
        for batch_data in pbar:
            img, depth, sam_feature, targets, info = batch_data
            results = model(batch_data, os.path.join(args.save_path, 'bezier_results'))
            iou, dice = metrix(results, targets, info, save_path=os.path.join(args.save_path, 'seg_results'))
            ious.append(iou)
            dices.append(dice)
            pbar.set_postfix({'Dice': dice, 'IOU': iou})


def metrix(results, targets, info, save_path=None):
    gt = np.stack([lm['landmark_mask'].cpu().numpy() for lm in targets[0]], -1)
    pred = np.zeros_like(gt)
    for m, lm in enumerate(results[0]):
        curves = lm['ctrl_points'].cpu().numpy()
        for curve_points in curves:
            for i in range(1, len(curve_points)):
                pt1 = tuple(map(int, curve_points[i - 1]))
                pt2 = tuple(map(int, curve_points[i]))
                pred[:,:,m] = cv2.line(pred[:,:,m].copy(), pt1, pt2, [1], 30)
    iou, dice = evaluation(pred, gt)
    if save_path is not None:
        save_img(pred, info, save_path, save_name=f'-{dice:.3f}')
        save_img(gt, info, save_path, save_name='-gt')
    return iou, dice

def save_img(img, info, save_path='test_results', save_name=''):
    os.makedirs(save_path, exist_ok=True)
    image = np.stack([img[:,:,1],img[:,:,0],img[:,:,2]], -1)*255
    save_name = os.path.join(save_path, info[0]['item_name']+f'{save_name}.png')
    cv2.imwrite(save_name, image)

def evaluation(pred, gt):
    smooth = 1e-5
    intersection = np.sum(pred * gt)
    dice = (2 * intersection + smooth) / (np.sum(pred) + np.sum(gt) + smooth)
    iou = dice / (2 - dice)

    return iou, dice



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path')
    parser.add_argument('--config', default='configs/config.yaml')
    parser.add_argument('--data_path')
    parser.add_argument('--save_path')
    args = parser.parse_args()
    os.makedirs(args.save_path, exist_ok=True)
    main(args=args)
