from math import pi
import math
import cv2
import numpy as np
import torch
import torch.nn as nn
from ultralytics.utils.ops import xywhr2xyxyxyxy

# 检查是否有可用的GPU
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def gaussian_label(label, num_class, u=0, sig=2.0):
    """
    转换成CSL Labels：
        用高斯窗口函数根据角度θ的周期性赋予gt labels同样的周期性，使得损失函数在计算边界处时可以做到“差值很大但loss很小”；
        并且使得其labels具有环形特征，能够反映各个θ之间的角度距离
    Args:
        label (float32):[1], theta class
        num_theta_class (int): [1], theta class num
        u (float32):[1], μ in gaussian function
        sig (float32):[1], σ in gaussian function, which is window radius for Circular Smooth Label
    Returns:
        csl_label (array): [num_theta_class], gaussian function smooth label
    """
    # 高斯函数
    x = torch.arange(-num_class/2, num_class/2)
    y_sig = torch.exp(-(x - u) ** 2 / (2 * sig ** 2))
    index = num_class/2 - label
    csl_label = torch.cat([y_sig[int(index):], y_sig[:int(index)]], dim=0)
    return csl_label
    
    # 矩形函数
    # x = torch.arange(-num_class/2, num_class/2)
    # # 生成矩形窗口（窗口半径范围内为1，其他为0）
    # y_rect = torch.where((x >= (u - sig)) & (x <= (u + sig)), 
    #                     torch.tensor(1.0), 
    #                     torch.tensor(0.0))
    # index = num_class/2 - label
    # csl_label = torch.cat([y_rect[int(index):], y_rect[:int(index)]], dim=0)
    # return csl_label
    
    # 脉冲函数
    # csl_label = torch.zeros(num_class)
    # # 将label转换为整数索引（考虑四舍五入和环形边界）
    # index = int(torch.round(label)) % num_class
    # # 设置对应位置为1
    # csl_label[index] = 1.0
    # return csl_label
    
    # 三角函数
    # x = torch.arange(-num_class/2, num_class/2)
    # distance = x - u  # 计算与中心点的距离
    
    # # 三角函数窗口（余弦平方窗）
    # y_sig = torch.cos((distance) * (math.pi / (2 * sig))) ** 2
    
    # # 创建掩码（仅保留窗口半径内的值）
    # mask = torch.abs(distance) <= sig
    # y_sig = y_sig * mask.float()
    
    # # 循环移位操作
    # index = int(num_class/2 - label)
    # csl_label = torch.cat([y_sig[index:], y_sig[:index]], dim=0)
    
    # return csl_label


def regular_theta(theta, mode='180', start=-pi/2):
    """
    limit theta ∈ [-pi/2, pi/2)
    """
    assert mode in ['360', '180']
    cycle = 2 * pi if mode == '360' else pi

    theta = theta - start
    theta = theta % cycle
    return theta + start

def csl_encode(pred_bboxes, target_bboxes, num_cls_thata=180, radius=2.0):
    # xywhr to poly
    # pred_polys = xywhr2xyxyxyxy(pred_bboxes)
    # target_polys = xywhr2xyxyxyxy(target_bboxes) # [n, [x1, y1], [x2, y2], [x3, y3], [x4, y4]] -> [n,x1,y1,x2,y2,x3,y3,x4,y4]
    # pred_polys = pred_polys.reshape(pred_polys.shape[0], -1)
    # target_polys = target_polys.reshape(target_polys.shape[0], -1) # [n, [x1, y1], [x2, y2], [x3, y3], [x4, y4]] -> [n,x1,y1,x2,y2,x3,y3,x4,y4]
    pred_polys = pred_bboxes.reshape(pred_bboxes.shape[0], -1)
    target_polys = target_bboxes.reshape(target_bboxes.shape[0], -1)
    pred_csl_labels = []
    for poly in pred_polys:
        # if isinstance(poly, torch.Tensor):
        #     poly = poly.detach().cpu().numpy()
        # poly = np.float32(poly.reshape(4, 2))
        # poly = poly.reshape(4, 2)
        # (x, y), (w, h), angle = cv2.minAreaRect(poly) # θ ∈ [0， 90]
        x, y, w, h, angle = poly
        angle = -angle # θ ∈ [-90， 0]
        theta = angle / 180 * pi # 转为pi制

        # trans opencv format to longedge format θ ∈ [-pi/2， pi/2]
        if w != max(w, h): 
            w, h = h, w
            theta += pi/2
        theta = regular_theta(theta) # limit theta ∈ [-pi/2, pi/2)
        angle = (theta * 180 / pi) + 90 # θ ∈ [0， 180)

        pred_csl_label = gaussian_label(label=angle, num_class=num_cls_thata, u=0, sig=radius)
        pred_csl_labels.append(pred_csl_label)    
    target_csl_labels = []
    for poly in target_polys:
        # if isinstance(poly, torch.Tensor):
        #    poly = poly.detach().cpu().numpy()
        # poly = np.float32(poly.reshape(4, 2))
        # poly = poly.reshape(4, 2)
        # (x, y), (w, h), angle = cv2.minAreaRect(poly) # θ ∈ [0， 90]
        x, y, w, h, angle = poly
        angle = -angle # θ ∈ [-90， 0]
        theta = angle / 180 * pi # 转为pi制

        # trans opencv format to longedge format θ ∈ [-pi/2， pi/2]
        if w != max(w, h): 
            w, h = h, w
            theta += pi/2
        theta = regular_theta(theta) # limit theta ∈ [-pi/2, pi/2)
        angle = (theta * 180 / pi) + 90 # θ ∈ [0， 180)

        target_csl_label = gaussian_label(label=angle, num_class=num_cls_thata, u=0, sig=radius)
        target_csl_labels.append(target_csl_label)
    # return np.array(pred_csl_labels), np.array(target_csl_labels)
    return torch.stack(pred_csl_labels), torch.stack(target_csl_labels)

def csl_loss(pred_bboxes, target_bboxes, target_scores_sum):
    # 计算角度差
    # pred_angle = pred_bboxes[:, 4]
    # target_angle = target_bboxes[:, 4]
    # angle_diff = torch.abs(pred_angle - target_angle)
    # return angle_diff.mean()
    
    pred_csl_labels, target_csl_labels = csl_encode(pred_bboxes, target_bboxes)
    
    # pred_csl_labels = torch.tensor(pred_csl_labels).to(device)
    # target_csl_labels = torch.tensor(target_csl_labels).to(device)
    
    BCEtheta = nn.BCEWithLogitsLoss()
    angle_loss = BCEtheta(pred_csl_labels, target_csl_labels)
    return angle_loss

def gmm_label(label, num_class, num_components=2, sig=2.0, shifts=[-5.0, 5.0], weights=[0.5, 0.5]):
    """
    生成GMM（高斯混合模型）标签：
        用多个高斯分布的加权和构建标签，保留角度的周期性特征，同时通过多峰分布更灵活地捕捉角度特征
    Args:
        label (float32): [1], 真实角度标签
        num_class (int): [1], 角度类别数量
        num_components (int): [1], GMM组件数量
        sig (float32): [1], 高斯分布的标准差
        shifts (list): [num_components], 各高斯组件相对于中心的偏移量
        weights (list): [num_components], 各高斯组件的权重
    Returns:
        gmm_label (tensor): [num_class], GMM混合标签
    """
    # 生成角度范围
    x = torch.arange(-num_class / 2, num_class / 2)
    total = torch.zeros_like(x, dtype=torch.float32)
    
    # 计算多个高斯分布的加权和
    for i in range(num_components):
        # 每个组件的均值 = 偏移量（相对于中心）
        mean = shifts[i]
        # 权重归一化
        weight = weights[i] / sum(weights)
        # 单个高斯分布
        gaussian = torch.exp(-(x - mean) **2 / (2 * sig** 2))
        total += weight * gaussian
    
    # 归一化处理，确保标签值在合理范围
    if total.sum() > 0:
        total = total / total.max()  # 用最大值归一化而非总和，保留峰值特征
    
    # 循环移位以适应角度周期性
    index = int(num_class / 2 - label)
    gmm_label = torch.cat([total[index:], total[:index]], dim=0)
    return gmm_label


def regular_theta(theta, mode='180', start=-pi/2):
    """限制theta范围在 [-pi/2, pi/2)"""
    assert mode in ['360', '180']
    cycle = 2 * pi if mode == '360' else pi

    theta = theta - start
    theta = theta % cycle
    return theta + start


def gmm_encode(pred_bboxes, target_bboxes, num_cls_theta=180, radius=2.0, 
               num_components=2, shifts=[-5.0, 5.0], weights=[0.5, 0.5]):
    """
    用GMM对角度进行编码
    Args:
        pred_bboxes/target_bboxes: 预测/目标边界框 (xywhr格式)
        num_cls_theta: 角度类别数
        radius: 高斯分布标准差
        num_components: GMM组件数量
        shifts: 各高斯组件偏移量
        weights: 各高斯组件权重
    Returns:
        预测和目标的GMM标签
    """
    pred_gmm_labels = []
    for bbox in pred_bboxes:
        x, y, w, h, angle = bbox
        # 转换角度格式为 [-90, 0]
        angle = -angle
        theta = angle / 180 * pi  # 转为弧度制

        # 转换为长边格式 (theta ∈ [-pi/2, pi/2])
        if w != max(w, h):
            w, h = h, w
            theta += pi/2
        theta = regular_theta(theta)  # 规范角度范围
        angle = (theta * 180 / pi) + 90  # 转换为 [0, 180) 范围

        # 生成GMM标签
        pred_label = gmm_label(
            label=angle,
            num_class=num_cls_theta,
            num_components=num_components,
            sig=radius,
            shifts=shifts,
            weights=weights
        )
        pred_gmm_labels.append(pred_label)
    
    target_gmm_labels = []
    for bbox in target_bboxes:
        x, y, w, h, angle = bbox
        angle = -angle
        theta = angle / 180 * pi

        if w != max(w, h):
            w, h = h, w
            theta += pi/2
        theta = regular_theta(theta)
        angle = (theta * 180 / pi) + 90

        target_label = gmm_label(
            label=angle,
            num_class=num_cls_theta,
            num_components=num_components,
            sig=radius,
            shifts=shifts,
            weights=weights
        )
        target_gmm_labels.append(target_label)
    
    return torch.stack(pred_gmm_labels), torch.stack(target_gmm_labels)


def gmm_loss(pred_bboxes, target_bboxes, target_scores_sum=None, num_cls_theta=180, 
             radius=2.0, num_components=2, shifts=[-5.0, 5.0], weights=[0.5, 0.5]):
    """
    计算GMM损失
    Args:
        pred_bboxes/target_bboxes: 预测/目标边界框
        其他参数: 同gmm_encode
    Returns:
        角度损失值
    """
    # 生成GMM标签
    pred_gmm_labels, target_gmm_labels = gmm_encode(
        pred_bboxes, 
        target_bboxes, 
        num_cls_theta=num_cls_theta,
        radius=radius,
        num_components=num_components,
        shifts=shifts,
        weights=weights
    )
    
    # 使用MSE损失（更适合连续分布的拟合）
    mse_loss = nn.MSELoss()
    angle_loss = mse_loss(pred_gmm_labels, target_gmm_labels)
    
    return angle_loss

from math import pi
import math
import torch
import torch.nn as nn


def regular_theta(theta, mode='180', start=-pi/2):
    """
    限制角度范围：[-pi/2, pi/2)
    """
    assert mode in ['360', '180']
    cycle = 2 * pi if mode == '360' else pi  # 周期：360度对应2pi，180度对应pi

    theta = theta - start
    theta = theta % cycle  # 取模运算实现周期性
    return theta + start


def get_processed_angle(bbox, mode='180'):
    """
    从边界框中提取并处理角度，转换为统一的表示形式
    """
    x, y, w, h, angle = bbox
    angle = -angle  # 转换为[-90, 0]范围
    theta = angle / 180 * pi  # 转换为弧度

    # 转换为长边格式（确保角度基于长边计算）
    if w != max(w, h):
        w, h = h, w
        theta += pi/2  # 调整角度以匹配长边
    
    theta = regular_theta(theta, mode=mode)  # 规范化角度范围
    angle_deg = (theta * 180 / pi) + 90  # 转换为[0, 180)度范围
    return angle_deg


def gwd_loss(pred_bboxes, target_bboxes, sigma=2.0, mode='180'):
    """
    高斯Wasserstein距离损失（GWD）
    计算预测角度与目标角度的高斯分布之间的Wasserstein距离
    
    Args:
        pred_bboxes: 预测边界框，格式为[N, (x, y, w, h, angle)]
        target_bboxes: 目标边界框，格式同上
        sigma: 高斯分布的标准差（固定值）
        mode: 角度范围模式，'180'或'360'
    Returns:
        平均GWD损失
    """
    # 提取并处理预测角度和目标角度
    pred_angles = []
    for bbox in pred_bboxes:
        angle = get_processed_angle(bbox, mode=mode)
        pred_angles.append(angle)
    pred_angles = torch.tensor(pred_angles, dtype=torch.float32)

    target_angles = []
    for bbox in target_bboxes:
        angle = get_processed_angle(bbox, mode=mode)
        target_angles.append(angle)
    target_angles = torch.tensor(target_angles, dtype=torch.float32)

    # 计算环形空间中的角度差（考虑周期性）
    cycle = 180.0 if mode == '180' else 360.0
    delta = torch.abs(pred_angles - target_angles)
    delta = torch.min(delta, cycle - delta)  # 取最小角度差（环形距离）

    # 定义高斯分布参数（均值为角度，标准差为sigma）
    # 这里假设预测和目标的高斯分布具有相同标准差
    sigma_pred = torch.full_like(delta, sigma)
    sigma_target = torch.full_like(delta, sigma)

    # 计算高斯Wasserstein距离的平方
    # 公式：W^2 = (μ1-μ2)^2 + (σ1-σ2)^2，其中μ为均值，σ为标准差
    gwd_squared = delta **2 + (sigma_pred - sigma_target)** 2
    
    # 返回平均损失（可根据需要使用开方后的距离）
    return torch.mean(gwd_squared)  # 或使用 torch.mean(torch.sqrt(gwd_squared))
    