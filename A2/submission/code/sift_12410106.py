import numpy as np
import cv2
from scipy.ndimage import filters

def get_features(image, x, y, feature_width, scales=None):
    """
    To start with, you might want to simply use normalized patches as your
    local feature. This is very simple to code and works OK. However, to get
    full credit you will need to implement the more effective SIFT descriptor
    (See Szeliski 4.1.2 or the original publications at
    http://www.cs.ubc.ca/~lowe/keypoints/)

    Your implementation does not need to exactly match the SIFT reference.
    Here are the key properties your (baseline) descriptor should have:
    (1) a 4x4 grid of cells, each feature_width/4. It is simply the
        terminology used in the feature literature to describe the spatial
        bins where gradient distributions will be described.
    (2) each cell should have a histogram of the local distribution of
        gradients in 8 orientations. Appending these histograms together will
        give you 4x4 x 8 = 128 dimensions.
    (3) Each feature should be normalized to unit length.

    You do not need to perform the interpolation in which each gradient
    measurement contributes to multiple orientation bins in multiple cells
    As described in Szeliski, a single gradient measurement creates a
    weighted contribution to the 4 nearest cells and the 2 nearest
    orientation bins within each cell, for 8 total contributions. This type
    of interpolation probably will help, though.

    You do not have to explicitly compute the gradient orientation at each
    pixel (although you are free to do so). You can instead filter with
    oriented filters (e.g. a filter that responds to edges with a specific
    orientation). All of your SIFT-like feature can be constructed entirely
    from filtering fairly quickly in this way.

    You do not need to do the normalize -> threshold -> normalize again
    operation as detailed in Szeliski and the SIFT paper. It can help, though.

    Another simple trick which can help is to raise each element of the final
    feature vector to some power that is less than one.

    Args:
    -   image: A numpy array of shape (m,n) or (m,n,c). can be grayscale or color, your choice
    -   x: A numpy array of shape (k,), the x-coordinates of interest points
    -   y: A numpy array of shape (k,), the y-coordinates of interest points
    -   feature_width: integer representing the local feature width in pixels.
            You can assume that feature_width will be a multiple of 4 (i.e. every
                cell of your local SIFT-like feature will have an integer width
                and height). This is the initial window size we examine around
                each keypoint.
    -   scales: Python list or tuple if you want to detect and describe features
            at multiple scales

    You may also detect and describe features at particular orientations.

    Returns:
    -   fv: A numpy array of shape (k, feat_dim) representing a feature vector.
            "feat_dim" is the feature_dimensionality (e.g. 128 for standard SIFT).
            These are the computed features.
    """
    assert image.ndim == 2, 'Image must be grayscale'
    #############################################################################
    # TODO: YOUR CODE HERE                                                      #
    # If you choose to implement rotation invariance, enabling it should not    #
    # decrease your matching accuracy.                                          #
    #############################################################################

    k = len(x)
    fv = np.zeros((k, 128))

    # 全局梯度计算
    dx = filters.sobel(image, axis=1)
    dy = filters.sobel(image, axis=0)

    # 计算幅值和方向 (角度范围 [-pi, pi])
    magnitude = np.sqrt(dx**2 + dy**2)
    orientation = np.arctan2(dy, dx)

    # 为每个兴趣点提取描述子
    half_width = feature_width // 2
    cell_size = feature_width // 4
    yy, xx = np.mgrid[0:feature_width, 0:feature_width]
    center = (feature_width - 1) / 2.0
    sigma = feature_width / 2.0
    gaussian_weight = np.exp(-((xx - center) ** 2 + (yy - center) ** 2) / (2 * sigma ** 2))
    
    for i in range(k):
        # 获取当前点的整数坐标
        cur_x, cur_y = int(round(x[i])), int(round(y[i]))
        
        y_start, y_end = cur_y - half_width, cur_y + half_width
        x_start, x_end = cur_x - half_width, cur_x + half_width
        
        # 检查是否越界
        if y_start < 0 or y_end > image.shape[0] or x_start < 0 or x_end > image.shape[1]:
            continue

        # 提取当前 Patch 的幅值和方向
        patch_mag = magnitude[y_start:y_end, x_start:x_end]
        patch_orientation = orientation[y_start:y_end, x_start:x_end]

        # 估计主方向并进行方向对齐，实现旋转不变性
        ori_hist = np.zeros(36)
        weighted_mag = patch_mag * gaussian_weight
        ori_idx = np.floor(((patch_orientation + np.pi) / (2 * np.pi)) * 36).astype(int) % 36
        for bin in range(36):
            ori_hist[bin] = np.sum(weighted_mag[ori_idx == bin])
        dominant_bin = np.argmax(ori_hist)
        dominant_theta = -np.pi + (dominant_bin + 0.5) * (2 * np.pi / 36)

        aligned_orientation = (patch_orientation - dominant_theta) % (2 * np.pi)
        patch_bins = np.floor((aligned_orientation / (2 * np.pi)) * 8).astype(int) % 8

        # 划分 4x4 网格并统计直方图
        feature_vector = []
        for row in range(4):
            for col in range(4):
                # 确定当前 Cell 的范围
                c_y_s, c_y_e = row * cell_size, (row + 1) * cell_size
                c_x_s, c_x_e = col * cell_size, (col + 1) * cell_size
                
                cell_mag = weighted_mag[c_y_s:c_y_e, c_x_s:c_x_e]
                cell_bins = patch_bins[c_y_s:c_y_e, c_x_s:c_x_e]
                
                # 计算该 Cell 的 8 方向直方图
                hist = np.zeros(8)
                for bin in range(8):
                    hist[bin] = np.sum(cell_mag[cell_bins == bin])
                
                feature_vector.append(hist)

        # 展平为 128 维
        v = np.array(feature_vector).flatten()

        # 归一化
        norm = np.linalg.norm(v)
        if norm > 1e-6:
            v /= norm

        # 截断并再次归一化
        v = np.clip(v, 0, 0.2)
        norm = np.linalg.norm(v)
        if norm > 1e-6:
            v /= norm

        fv[i, :] = v
    #############################################################################
    #                             END OF YOUR CODE                              #
    #############################################################################
    return fv
