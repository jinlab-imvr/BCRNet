from bezier import BezierCurve, plot_bezier, plot_points, plot_curve
import json
import glob
import os
import numpy as np
from collections import defaultdict
import tqdm
import cv2
import xml.etree.ElementTree as ET

def resize(points, src_shape, dst_shape=(1,1)):
    points = np.array(points, dtype=float)/np.array([src_shape])*np.array([dst_shape])
    return points

def generate_beziers(src_path, dst_path, degree=5, curve_points_num=25, num_class=3, image_shape=(1080,1920),linewidth=30):
    json_files = glob.glob(os.path.join(src_path, '*.json'))
    os.makedirs(dst_path, exist_ok=True)
    
    pb = BezierCurve(degree)
    for json_file in tqdm.tqdm(sorted(json_files)):
        name = os.path.basename(json_file)[:-5]
        with open(json_file, 'r') as f:
            data = json.load(f)

        curves = defaultdict(list)
        shape = (data['imageWidth'], data['imageHeight'])
        for curve in data['shapes']:
            points = curve['points']
            label = curve['label']
            if label.startswith('r'):
                label = 'ridge'
            elif label.startswith('s'):
                label = 'silhouette'
            elif label.startswith('l'):
                label = 'ligament'
            curves[label].append(resize(points, shape))
    
        gt = []
        
        landmark_list = ['silhouette', 'ligament', 'ridge']
        for lm_idx, label in enumerate(landmark_list):
            gt.append({})
            lm_ctrl_points = []
            lm_curve_points = []
            landmark_mask = np.zeros(image_shape)
            for curve_idx, curve in enumerate(curves[label]):
                ctrl_points = pb.fit_bezier(curve, 1 if label=='ligament' else 0)
                curve_point = pb._get_interpolated_points(curve, curve_points_num)

                lm_ctrl_points += ctrl_points
                lm_curve_points.append(curve_point)     
                for pt1, pt2 in zip(curve[:-1], curve[1:]):
                    cv2.line(landmark_mask, (pt1*[image_shape[1], image_shape[0]]).astype('int'),
                             (pt2*[image_shape[1], image_shape[0]]).astype('int'), [1], linewidth)

            gt[lm_idx]['ctrl_points'] = np.stack(lm_ctrl_points, 0) if len(lm_ctrl_points) > 0 else np.empty([0,degree+1,2])
            gt[lm_idx]['curve_points'] = np.stack(lm_curve_points, 0) if len(lm_ctrl_points) > 0 else np.empty([0,curve_points_num,2])
            gt[lm_idx]['landmark_mask'] = landmark_mask

        np.savez(os.path.join(dst_path, name), gt=gt)
        
        
def resize_images(image_path, target_shape=(1920, 1080)):
    img_files = glob.glob(os.path.join(image_path, '*'))
    for image in tqdm.tqdm(img_files):
        img = cv2.imread(image)
        img = cv2.resize(img, target_shape)
        cv2.imwrite(image, img)
        
        
def plot_curves(src_path, dst_path, degree=5, point_num=25):
    json_files = glob.glob(os.path.join(src_path, '*.json'))
    os.makedirs(os.path.join(dst_path, 'plots'), exist_ok=True)
    
    for json_file in tqdm.tqdm(sorted(json_files)):
        name = os.path.basename(json_file)[:-5]
        gt = np.load(os.path.join(dst_path, name+'.npz'), allow_pickle=True)['gt']
        
        image = None
        colors = np.array([[0,0,1],[1,0,0],[0,1,0]])
        for i, gt_i in enumerate(gt):
            ctrl_points = gt_i['ctrl_points']
            curve_points = gt_i['curve_points']
            for j, (ctr, curve) in enumerate(zip(ctrl_points, curve_points)):

                color = (colors[i]*255).clip(0,255).tolist()
                image = plot_bezier(ctr, image=image, color=color, degree=degree, point_num=point_num)
                image = plot_points(curve, image=image, color=color, marker=3)
            
        
        with open(json_file, 'r') as f:
            data = json.load(f)

        curves = defaultdict(list)
        shape = (data['imageWidth'], data['imageHeight'])
        for curve in data['shapes']:
            points = curve['points']
            label = curve['label']
            if label.startswith('r'):
                label = 'ridge'
            elif label.startswith('s'):
                label = 'silhouette'
            elif label.startswith('l'):
                label = 'ligament'
            curves[label].append(resize(points, shape))
        for i, label in enumerate(['silhouette', 'ligament', 'ridge']):
            if label in curves.keys():
                curve = np.concatenate(curves[label], 0)
                image = plot_points(curve, image=image, color=(colors[i]*125).tolist(), marker=1)
        cv2.imwrite(os.path.join(dst_path, 'plots', name+'.png'), image)
            

def convertXml2Json(src_folder):
    labels_folder = os.path.dirname(src_folder)+'/labels'
    os.makedirs(labels_folder, exist_ok=True)
    
    for file in tqdm.tqdm(glob.glob(src_folder+'/*.xml')):
        save_name = os.path.join(labels_folder, os.path.basename(file)[:-4]+'.json')
        shape = (3840, 2160) if 'patient10_' in file else (1920, 1080)
        labels = {'imageWidth': shape[0], 'imageHeight': shape[1], 'shapes':[]}
        tree = ET.parse(file)
        root = tree.getroot()

        for contour in root.findall('contour'):
            label = contour.find('contourType').text.lower()
            points = []
            for x,y  in zip(contour.find('imagePoints/x').text.split(','),
                            contour.find('imagePoints/y').text.split(',')):
                points.append([x,y])
            labels['shapes'].append({'label': label, 'points': points})
        
        with open(save_name, 'w') as f:
            f.write(json.dumps(labels))


def generate_mask_gt(folder):
    json_files = glob.glob(os.path.join(folder, 'labels', '*.json'))
    os.makedirs(os.path.join(folder, 'masks_gt'), exist_ok=True)
    
    for json_file in tqdm.tqdm(sorted(json_files)):
        name = os.path.basename(json_file)[:-5]
        with open(json_file, 'r') as f:
            data = json.load(f)
        curves = defaultdict(list)
        shape = (data['imageWidth'], data['imageHeight'])
        image = None
        for curve in data['shapes']:
            points = curve['points']
            label = curve['label'].lower()
            if label.startswith('r'):
                color = (0,0,255)
            elif label.startswith('s'):
                color = (0,255,0)
            elif label.startswith('l'):
                color = (255,0,0)
            points = resize(points, shape)
            image = plot_curve(points, image=image, color=color, linewidth=30)
        cv2.imwrite(os.path.join(folder, 'masks_gt', name+'.png'), image)
