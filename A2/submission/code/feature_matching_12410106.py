import numpy as np


def match_features(features1, features2, x1, y1, x2, y2):
    """
    This function does not need to be symmetric (e.g. it can produce
    different numbers of matches depending on the order of the arguments).

    To start with, simply implement the "ratio test", equation 4.18 in
    section 4.1.3 of Szeliski. There are a lot of repetitive features in
    these images, and all of their descriptors will look similar. The
    ratio test helps us resolve this issue (also see Figure 11 of David
    Lowe's IJCV paper).

    For extra credit you can implement various forms of spatial/geometric
    verification of matches, e.g. using the x and y locations of the features.

    Args:
    -   features1: A numpy array of shape (n,feat_dim) representing one set of
            features, where feat_dim denotes the feature dimensionality
    -   features2: A numpy array of shape (m,feat_dim) representing a second set
            features (m not necessarily equal to n)
    -   x1: A numpy array of shape (n,) containing the x-locations of features1
    -   y1: A numpy array of shape (n,) containing the y-locations of features1
    -   x2: A numpy array of shape (m,) containing the x-locations of features2
    -   y2: A numpy array of shape (m,) containing the y-locations of features2

    Returns:
    -   matches: A numpy array of shape (k,2), where k is the number of matches.
            The first column is an index in features1, and the second column is
            an index in features2
    -   confidences: A numpy array of shape (k,) with the real valued confidence for
            every match

    'matches' and 'confidences' can be empty e.g. (0x2) and (0x1)
    """
    #############################################################################
    # TODO: YOUR CODE HERE                                                        #
    #############################################################################

    matches = []
    confidences = []

    n = features1.shape[0]
    m = features2.shape[0]
    for i in range(n):
        dists = np.linalg.norm(features2 - features1[i], axis=1)
        if len(dists) < 2:
            continue
        nearest_idx = np.argmin(dists)
        nearest_dist = dists[nearest_idx]
        dists[nearest_idx] = np.inf
        second_nearest_dist = np.min(dists)

        if nearest_dist < 0.8 * second_nearest_dist:
            matches.append([i, nearest_idx])
            confidences.append(1 - nearest_dist / second_nearest_dist)

    #############################################################################
    #                             END OF YOUR CODE                              #
    #############################################################################
    return np.array(matches), np.array(confidences)
