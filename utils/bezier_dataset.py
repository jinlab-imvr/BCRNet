from torch.utils.data import Dataset
import numpy as np
import os
import glob
import cv2
import torch
import torch.nn.functional as F

def collate_fun(batch):
    images = torch.stack([b[0] for b in batch],0)
    depths = torch.stack([b[1] for b in batch],0)
    sam_feature = torch.stack([b[2] for b in batch],0)
    targets = [b[3] for b in batch]
    infos = [b[4] for b in batch]
    return images, depths, sam_feature, targets, infos

class BezierDataset(Dataset):
    def __init__(self, data_path, image_size=(1024,1024), device='cuda'):
        super().__init__()
        self.data_path = data_path
        self.image_size = image_size
        self.device = device
        image_names = glob.glob(os.path.join(data_path, 'images', '*.jpg'))
        self.item_names = [os.path.basename(name)[:-4] for name in image_names]
        self.item_names.sort()
        
    def load_image(self, item_name):
        path = os.path.join(self.data_path, 'images', item_name+'.jpg')
        img = cv2.imread(path)
        image_size = img.shape[:2]
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, self.image_size).astype('float32') / 255.
        return torch.from_numpy(img).to(self.device), image_size
    
    def load_depth(self, item_name):
        path = os.path.join(self.data_path, 'depth_AdelaiDepth', item_name+'.png')
        img = cv2.imread(path, 0)
        img = cv2.resize(img, self.image_size).astype('float32')
        return torch.from_numpy(img).to(self.device)
    
    def load_sam_feature(self, item_name):
        path = os.path.join(self.data_path, 'sam', item_name+'.npy')
        feature = np.load(path)
        return torch.from_numpy(feature).to(self.device)
    
    def load_pseudo_image(self, item_name):
        path = os.path.join(self.data_path, 'masks_gt', item_name+'.png')
        img = cv2.imread(path)
        image_size = img.shape[:2]
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, self.image_size).astype('float32') / 255.
        
        return torch.from_numpy(img).to(self.device), image_size
        
    def load_bezier_gt(self, item_name):
        path = os.path.join(self.data_path, 's_bezier', item_name+'.npz')
        bezier_data = np.load(path,allow_pickle=True)
        landmark_list = ['silhouette', 'ligament', 'ridge']
        source = []
        for i, (label, data) in enumerate(zip(landmark_list, bezier_data['gt'])):
            ctrl_points = torch.from_numpy(data['ctrl_points']).float().to(self.device)
            curve_points = torch.from_numpy(data['curve_points']).float().to(self.device)
            landmark_mask = torch.from_numpy(data['landmark_mask']).float().to(self.device)
            source.append({'label': label, 'ctrl_points':ctrl_points, 'class_id':torch.LongTensor([i]).to(self.device),
                                 'curve_points':curve_points, 'landmark_mask':landmark_mask})
        return source

    def __getitem__(self, index):
        item_name = self.item_names[index]
        img, img_size = self.load_image(item_name)
        # img, img_size = self.load_pseudo_image(item_name)
        img = img.permute(2,0,1)
        sam_feature = self.load_sam_feature(item_name)
        depth = self.load_depth(item_name)
        target = self.load_bezier_gt(item_name)
        info = {'img_size':torch.as_tensor(img_size), 'item_name':item_name, 'image_path': os.path.join(self.data_path, 'masks_gt', item_name+'.png')}
        return img, depth, sam_feature, target, info
    
    def __len__(self):
        return len(self.item_names)
 
