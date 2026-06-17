import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter, gaussian_filter1d, maximum_filter
from scipy.ndimage import maximum_filter

def get_interest_points(image, feature_width, alpha=0.05, n_to_keep=1500):
        """
        Implement the Harris corner detector (See Szeliski 4.1.1) to start with.
        You can create additional interest point detector functions (e.g. MSER)
        for extra credit.

        If you're finding spurious interest point detections near the boundaries,
        it is safe to simply suppress the gradients / corners near the edges of
        the image.

        Useful in this function in order to (a) suppress boundary interest
        points (where a feature wouldn't fit entirely in the image, anyway)
        or (b) scale the image filters being used. Or you can ignore it.

        By default you do not need to make scale and orientation invariant
        local features.

        The lecture slides and textbook are a bit vague on how to do the
        non-maximum suppression once you've thresholded the cornerness score.
        You are free to experiment. For example, you could compute connected
        components and take the maximum value within each component.
        Alternatively, you could run a max() operator on each sliding window. You
        could use this to ensure that every interest point is at a local maximum
        of cornerness.

        Args:
        -   image: A numpy array of shape (m,n,c),
                image may be grayscale of color (your choice)
        -   feature_width: integer representing the local feature width in pixels.
        -   alpha: Harris corner detector parameter
        -   n_to_keep: integer representing the number of interest points to keep

        Returns:
        -   x: A numpy array of shape (N,) containing x-coordinates of interest points
        -   y: A numpy array of shape (N,) containing y-coordinates of interest points
        -   confidences (optional): numpy nd-array of dim (N,) containing the strength
                of each interest point
        -   scales (optional): A numpy array of shape (N,) containing the scale at each
                interest point
        -   orientations (optional): A numpy array of shape (N,) containing the orientation
                at each interest point
        """
        confidences, scales, orientations = None, None, None
        #############################################################################
        # TODO: YOUR HARRIS CORNER DETECTOR CODE HERE
        #############################################################################

        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

        # Compute Ix and Iy using derivatives of Gaussians
        Ix = gaussian_filter1d(image, sigma=1, axis=1, order=1)
        Iy = gaussian_filter1d(image, sigma=1, axis=0, order=1)

        # Compute the outer products ---
        Ixx = Ix**2
        Iyy = Iy**2
        Ixy = Ix * Iy

        # Convolve with a larger Gaussian (Windowing) ---
        Sxx = gaussian_filter(Ixx, sigma=1.5)
        Syy = gaussian_filter(Iyy, sigma=1.5)
        Sxy = gaussian_filter(Ixy, sigma=1.5)

        # Compute Harris response (Interest measure) ---
        det_M = Sxx * Syy - Sxy**2
        trace_M = Sxx + Syy
        R = det_M - alpha * (trace_M**2)

        local_max = (R == maximum_filter(R, size=3))

        not_boundary = np.ones_like(R, dtype=bool)
        not_boundary[:feature_width//2, :] = False
        not_boundary[-feature_width//2:, :] = False
        not_boundary[:, :feature_width//2] = False
        not_boundary[:, -feature_width//2:] = False

        threshold = 0.01 * R.max()

        corners_mask = (R > threshold) & local_max & not_boundary
        y, x = np.where(corners_mask)
        corners_values = R[corners_mask]

        #############################################################################
        # TODO: YOUR ADAPTIVE NON-MAXIMAL SUPPRESSION CODE HERE                     #
        # While most feature detectors simply look for local maxima in              #
        # the interest function, this can lead to an uneven distribution            #
        # of feature points across the image, e.g., points will be denser           #
        # in regions of higher contrast. To mitigate this problem, Brown,           #
        # Szeliski, and Winder (2005) only detect features that are both            #
        # local maxima and whose response value is significantly (10%)              #
        # greater than that of all of its neighbors within a corners_values r. The          #
        # goal is to retain only those points that are a maximum in a               #
        # neighborhood of corners_values r pixels. One way to do so is to sort all          #
        # points by the response strength, from large to small response.            #
        # The first entry in the list is the global maximum, which is not           #
        # suppressed at any corners_values. Then, we can iterate through the list           #
        # and compute the distance to each interest point ahead of it in            #
        # the list (these are pixels with even greater response strength).          #
        # The minimum of distances to a keypoint's stronger neighbors               #
        # (multiplying these neighbors by >=1.1 to add robustness) is the           #
        # corners_values within which the current point is a local maximum. We              #
        # call this the suppression corners_values of this interest point, and we           #
        # save these suppression radii. Finally, we sort the suppression            #
        # radii from large to small, and return the n keypoints                     #
        # associated with the top n suppression radii, in this sorted               #
        # orderself. Feel free to experiment with n, we used n=1500.                #
        #                                                                           #
        # See:                                                                      #
        # https://www.microsoft.com/en-us/research/wp-content/uploads/2005/06/cvpr05.pdf
        # or                                                                        #
        # https://www.cs.ucsb.edu/~holl/pubs/Gauglitz-2011-ICIP.pdf                 #
        #############################################################################

        # Sort corners by response strength
        sort_indices = np.argsort(-corners_values)
        corners_values = corners_values[sort_indices]
        x = x[sort_indices]
        y = y[sort_indices]
        y, x, confidences = apply_anms(y, x, corners_values, n_to_keep=n_to_keep)
        return x, y, confidences, scales, orientations
        #############################################################################
        #                             END OF YOUR CODE                              #
        #############################################################################


def apply_anms(y, x, corners_values, n_to_keep=1500):
    num_responses = len(corners_values)
    if num_responses <= n_to_keep:
        return y, x, corners_values

    # 1. 初始化抑制半径数组，初始值设为无穷大
    radii = np.full(num_responses, np.inf)
    
    # 2. 鲁棒性因子 (10% 增量)
    robust_threshold = 1.1

    # 3. 计算每个点的抑制半径
    for i in range(num_responses):
        # 寻找比当前点强 10% 以上的所有点的索引
        stronger_indices = np.where(corners_values > robust_threshold * corners_values[i])[0]
        
        if stronger_indices.size > 0:
            # 计算当前点到所有更强点的欧氏距离
            dists = np.sqrt((y[i] - y[stronger_indices])**2 + 
                            (x[i] - x[stronger_indices])**2)
            radii[i] = np.min(dists)

    # 4. 根据计算出的半径 radii 进行降序排列
    anms_indices = np.argsort(-radii)
    
    # 5. 返回前 n 个点
    top_indices = anms_indices[:n_to_keep]
    return y[top_indices], x[top_indices], corners_values[top_indices]
