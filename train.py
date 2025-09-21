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
import wandb


def cal_loss(loss_dict, loss_weight):
    loss = 0
    for key, value in loss_dict.items():
        if key in loss_weight:
            loss += loss_weight[key] * value
        else:
            loss += value
    return loss


def main(args):
    wandb.init(project='landmark_ori',name=args.save_path)
    device = 'cuda:0'
    train_dataset = BezierDataset(os.path.join(args.data_path, 'Train'), device=device)
    val_dataset = BezierDataset(os.path.join(args.data_path, 'Val'), device=device)
    train_loader = DataLoader(train_dataset, batch_size=args.bs, shuffle=True, collate_fn=collate_fun)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, collate_fn=collate_fun)
    
    cfg = load_config(args.config)

    model = TransformerPureDetector(cfg).to(device)
    start_epoch = 0
    if args.model_path:
        model_checkpoint = torch.load(args.model_path)
        start_epoch = int(args.model_path.split('-')[-1][:-3])
        wandb.log({'loss':0},step=len(train_loader)*start_epoch)
        model.load_state_dict(model_checkpoint['model'])

    optimizer = torch.optim.Adam([{'params': model.parameters()}], lr=1e-5, weight_decay=1e-4)

    sigmoid_weight = lambda e: 1-torch.sigmoid((e-10)/2)
   
    for epoch in range(start_epoch+1, args.epoch+1):
        loss_weights = {'loss_ce_enc': 1-sigmoid_weight(epoch),
                        'loss_pos_enc':sigmoid_weight(epoch),
                        'segmentation_loss': sigmoid_weight(epoch)}
        pbar = tqdm(train_loader)
        model.train()
        for batch_data in pbar:
            results = model(batch_data, return_loss=True)
            loss = cal_loss(results, loss_weights)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            pbar.set_postfix({'epoch':epoch,'loss': loss.item()})
            wandb.log({'epoch':epoch,'loss': loss.item()})
        if epoch % 10==0:
            # model.eval()
            with torch.no_grad():
                torch.save({'model': model.state_dict()}, args.save_path + f"/epoch-{epoch}.pt")
                    
                pbar = tqdm(val_loader)
                ious = []
                dices = []
                for batch_data in pbar:
                    img, depth, sam_feature, targets, info = batch_data
                    results = model(batch_data)
                    iou, dice = metrix(results, targets)
                    ious.append(iou)
                    dices.append(dice)
                    pbar.set_postfix({'Val_epoch':epoch,'Dice': dice, 'IOU': iou})
                wandb.log({'epoch':epoch,'Dice':np.mean(dices),'IOU': np.mean(ious)})

def metrix(results, targets):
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
    return iou, dice


def evaluation(pred, gt):
    smooth = 1e-5
    intersection = np.sum(pred * gt)
    dice = (2 * intersection + smooth) / (np.sum(pred) + np.sum(gt) + smooth)
    iou = dice / (2 - dice)

    return iou, dice
            

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', default=None)
    parser.add_argument('--config', default='configs/config.yaml')
    parser.add_argument('--data_path')
    parser.add_argument('--epoch', type=int)
    parser.add_argument('--bs', type=int)
    parser.add_argument('--save_path')
    args = parser.parse_args()
    os.makedirs(args.save_path, exist_ok=True)
    main(args=args)
