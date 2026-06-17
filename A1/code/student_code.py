import numpy as np
from utils import im_range

def my_imfilter(image, filter, mode='reflect'):
  """
  Apply a filter to an image. Return the filtered image.

  Args
  - image: numpy nd-array of dim (m, n, c)
  - filter: numpy nd-array of dim (k, k)
  Returns
  - filtered_image: numpy nd-array of dim (m, n, c)

  HINTS:
  - You may not use any libraries that do the work for you. Using numpy to work
    with matrices is fine and encouraged. Using opencv or similar to do the
    filtering for you is not allowed.
  - I encourage you to try implementing this naively first, just be aware that
    it may take an absurdly long time to run. You will need to get a function
    that takes a reasonable amount of time to run so that the TAs can verify
    your code works.
  - Remember these are RGB images, accounting for the final image dimension.
  """

  assert filter.shape[0] % 2 == 1
  assert filter.shape[1] % 2 == 1

  ############################
  ### TODO: YOUR CODE HERE ###

  # (1) support grayscale and color images
  # (2) support arbitrary shaped filters, as long as both dimensions are odd
  # (3) pad the input image with zeros or reflected image content
  # (4) return a filtered image which is the same resolution as the input image.
  if image.ndim == 2:
    image = image[:, :, np.newaxis]
  m, n, c = image.shape
  k1, k2 = filter.shape

  # same padding
  pad1 = (k1-1) // 2 
  pad2 = (k2-1) // 2 
  im_pad = np.pad(image, ((pad1, pad1), (pad2, pad2), (0, 0)), mode=mode)

  filtered_image = np.zeros_like(image)
  for i in range(m):
    for j in range(n):
      for k in range(c):
        filtered_image[i, j, k] = np.sum(im_pad[i:i+k1, j:j+k2, k] * filter)

  if filtered_image.ndim == 3 and filtered_image.shape[2] == 1:
    filtered_image = filtered_image[:, :, 0]
    
  ### END OF STUDENT CODE ####
  ############################

  return filtered_image

def create_hybrid_image(image1, image2, filter):
  """
  Takes two images and creates a hybrid image. Returns the low
  frequency content of image1, the high frequency content of
  image 2, and the hybrid image.

  Args
  - image1: numpy nd-array of dim (m, n, c)
  - image2: numpy nd-array of dim (m, n, c)
  Returns
  - low_frequencies: numpy nd-array of dim (m, n, c)
  - high_frequencies: numpy nd-array of dim (m, n, c)
  - hybrid_image: numpy nd-array of dim (m, n, c)

  HINTS:
  - You will use your my_imfilter function in this function.
  - You can get just the high frequency content of an image by removing its low
    frequency content. Think about how to do this in mathematical terms.
  - Don't forget to make sure the pixel values are >= 0 and <= 1. This is known
    as 'clipping'.
  - If you want to use images with different dimensions, you should resize them
    in the notebook code.
  """

  assert image1.shape[0] == image2.shape[0]
  assert image1.shape[1] == image2.shape[1]
  assert image1.shape[2] == image2.shape[2]

  ############################
  ### TODO: YOUR CODE HERE ###

  low_frequencies = my_imfilter(image1, filter)
  high_frequencies = image2 - my_imfilter(image2, filter)
  hybrid_image = low_frequencies + high_frequencies


  ### END OF STUDENT CODE ####
  ############################

  return low_frequencies, im_range(high_frequencies), im_range(hybrid_image)
