import torch
import numpy as np
from shapely.geometry import LineString
from scipy.special import comb as n_over_k
from scipy.spatial import distance
import cv2
# import einx



class BezierCurve(object):
    def __init__(self, num_degree=4, num_points=100, margin=5e-5, threshold=5e-3):
        super().__init__()
        self.num_points = num_points
        self.num_degree = num_degree
        self.margin = margin
        self.bezier_coefficient = self._get_coef_N(num_points)
        self.threshold = threshold
        
    def get_pinv_coef_N(self, N):
        return np.linalg.pinv(self._get_coef_N(N))
        
    def _get_coef_N(self, N):
        return self._get_bezier_coefficients(np.linspace(0, 1, N))


    def _get_bezier_coefficients(self, t_list):
        bernstein_fn = lambda n, t, k: (t ** k) * ((1 - t) ** (n - k)) * n_over_k(n, k)
        bezier_coefficient_fn = \
            lambda ts: [[bernstein_fn(self.num_degree, t, k) for k in range(self.num_degree + 1)] for t in t_list]
        return np.array(bezier_coefficient_fn(t_list))

    def _get_interpolated_points(self, points, point_num):
        line = LineString(points)
        distances = np.linspace(0, line.length, point_num)
        sampled_points = np.array([list(line.interpolate(distance).coords) for distance in distances]).reshape(-1, 2)
        return sampled_points

    def _get_chamfer_distance(self, points_before, points_after):
        dist = distance.cdist(points_before, points_after)
        dist1 = np.min(dist, 1)
        return dist1.max()

    def bezier_fitting(self, curve_pts):
        if len(curve_pts) <= self.num_degree:
            curve_pts = self._get_interpolated_points(curve_pts, 2*self.num_degree)
        bezier_ctrl_pts = self.get_pinv_coef_N(len(curve_pts))@curve_pts
        bezier_ctrl_pts = np.concatenate([curve_pts[0:1], bezier_ctrl_pts[1:-1], curve_pts[-1:]], axis=0)
        curve_pts_recovery = self.bezier_coefficient @ bezier_ctrl_pts
        criterion = self._get_chamfer_distance(curve_pts, curve_pts_recovery).item()
        return bezier_ctrl_pts, criterion

    @staticmethod
    def sequence_reverse(ctr_points, dim=1):
        p1, p2 = ctr_points[0], ctr_points[-1]
        if p1[dim] > p2[dim]:
            ctr_points = np.flip(ctr_points, 0)
        return ctr_points
    
    @staticmethod
    def cal_curvature(points):
        x, y  = points[:,0], points[:,1]
        dx, dy = np.gradient(x), np.gradient(y)
        ddx, ddy = np.gradient(dx), np.gradient(dy)
        
        curvature = np.abs(dx*ddy-dy*ddx)/(dx**2+dy**2)**1.5
        return curvature
    
    
    def fit_piecewise_bezier(self, curve_pts, reverse_dim=0):
        curve_pts = self.sequence_reverse(curve_pts, reverse_dim)
        ctr_points_piecewise = []
        num_points = curve_pts.shape[0]
        start, end = 0, num_points - 1
        while start < end:
            ctr_points, loss = self.bezier_fitting(curve_pts[start: end + 1])
            if loss < self.threshold:
                start, end = end, num_points - 1
                ctr_points_piecewise.append(ctr_points)
            else:
                end = end - 1
        return ctr_points_piecewise
    
    def fit_bezier(self, curve_pts, reverse_dim=0):
        curve_pts = self.sequence_reverse(curve_pts, reverse_dim)
        ctr_points, loss = self.bezier_fitting(curve_pts)
        return [ctr_points]
    
    def interpolate_bezier(self, ctr_points, point_num):
        return self._get_coef_N(point_num) @ ctr_points

    
    # def interpolate_batch_bezier(self, ctr_points_piecewise):
    #     # ctr_points_piecewise: [B, P, D, c]
    #     ctr_points = np.concatenate([ctr_points_piecewise[:, :-1], ctr_points_piecewise[:, 1:,0:1]], 2)
        
    #     curve_points_piecewise = einx.dot("b[d]c,n[d]->bnc", ctr_points, self.bezier_coefficient.to(ctr_points.device))
    #     return curve_points_piecewise

def plot_curve(curve_points, save_path=None, image=None, image_shape=(1080,1920,3), color=(255,0,0), linewidth=15):
    image = np.zeros(image_shape) if image is None else image.copy()
    image_shape = image.shape[1::-1]
    curve_points = curve_points*np.array([image_shape])
    for j, (p1, p2) in enumerate(zip(curve_points[:-1], curve_points[1:])):
        image = cv2.line(image, np.array(p1,'int'), np.array(p2,'int'), [max(c,0) for c in color], linewidth)
    if save_path is not None:
        cv2.imwrite(save_path, image)
    else:
        return image
        
def plot_bezier(ctr_points, save_path=None, image=None, degree=4, point_num=20, image_shape=(1080,1920,3),color=(255,0,0)):
    pb = BezierCurve(degree)
    curve_points = pb.interpolate_bezier(ctr_points, point_num)
    return plot_points(curve_points, save_path, image, image_shape, color=color)


def plot_points(curve_points, save_path=None, image=None, image_shape=(1080,1920,3), color=(0,0,255), marker=0):
    image = np.zeros(image_shape) if image is None else image.copy()
    image_shape = image.shape[1::-1]
    curve_points = curve_points*np.array([image_shape])
    for p in curve_points:
        image = cv2.drawMarker(image, np.array(p,'int'), color, markerType=marker, markerSize=50, thickness=3)
    if save_path is not None:
        cv2.imwrite(save_path, image)
    else:
        return image
    
    
    

if __name__ == '__main__':
    import json
    from collections import defaultdict
    path = '/mnt/iMVR/liqian/D2GPLand/data/Val/labels/Patient_32_0083400.json'
    with open(path, 'r') as f:
        data = json.load(f)

    def resize(points, src_shape, dst_shape=(1,1)):
        points = np.array(points)/np.array([src_shape])*np.array([dst_shape])
        return points


    curves = defaultdict(list)
    # Iterate over shapes in data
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
    
    degree_num = 5
    pb = BezierCurve(degree_num)
    ctr_points = pb.fit_bezier(curves['ridge'][0])
    curve_points = pb.interpolate_bezier(ctr_points, 25)
    point_img = None
    bezier_img = None
    for ctr, curve in zip(ctr_points, curve_points):
        point_img = plot_points(curve, image = point_img)
        bezier_img = plot_bezier(ctr, degree=degree_num, point_num=20, image=bezier_img)
    cv2.imwrite('test.png', point_img)
    cv2.imwrite('test1.png', bezier_img)
    plot_points(curves['ridge'][0], save_path='test2.png')
    # print(ctr_points_picecewise)
