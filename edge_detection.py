import cv2
import numpy as np
import argparse

def smooth(img):

    kernel_size = 3
    pad = kernel_size
    height, width, channels = img.shape

    smoothed_img = np.zeros_like(img)
    padded_img = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode='constant', constant_values=0)

    for i in range(height):
        for j in range(width):
            for c in range(channels):
                smoothed_img[i, j, c] = np.mean(padded_img[i:i+kernel_size, j:j+kernel_size, c])

    return smoothed_img

def conv2d(im, kernel):

    if len(im.shape) == 2:
        h, w = im.shape
        ch = 1
        im = im[:, :, np.newaxis]
    else:
        h, w, ch = im.shape

    kh, kw = kernel.shape
    pad = kh

    padded_im = np.pad(im, ((pad, pad), (pad, pad), (0, 0)), mode='constant', constant_values=0)
    convolved = np.zeros((h, w, ch), dtype=np.float32)

    for y in range(h):
        for x in range(w):
            for c in range(ch):
                convolved[y, x, c] = np.sum(kernel * padded_im[y:y + kh, x:x + kw, c])

    if ch == 1:
        return convolved[:, :, 0]
    return convolved

def compute_gradients(im, out_name):

    if len(im.shape) == 3:
        im = np.dot(im[...,:3], [0.2989, 0.5870, 0.1140])

    Gx_kernel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    Gy_kernel = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])

    Gx = conv2d(im, Gx_kernel)
    Gy = conv2d(im, Gy_kernel)

    magnitude = np.sqrt(Gx ** 2 + Gy ** 2)
    orientation = np.arctan2(Gy, Gx) * (180 / np.pi)

    cv2.imwrite('%s_gx.png' % out_name, np.abs(Gx).astype(np.uint8))
    cv2.imwrite('%s_gy.png' % out_name, np.abs(Gy).astype(np.uint8))
    cv2.imwrite('%s_grad.png' % out_name, np.clip(magnitude, 0, 255).astype(np.uint8))
    cv2.imwrite('%s_orit.png' % out_name, np.clip(orientation, 0, 255).astype(np.uint8))

    return magnitude, orientation

def NMS(magnitude, orientation):

    h, w = magnitude.shape
    output = np.zeros((h, w), dtype=np.uint8)
    angle = orientation % 180

    for i in range(1, h - 1):
        for j in range(1, w - 1):
            q, r = 255, 255
            if (0 <= angle[i, j] < 22.5) or (157.5 <= angle[i, j] <= 180):
                q = magnitude[i, j + 1]
                r = magnitude[i, j - 1]
            elif 22.5 <= angle[i, j] < 67.5:
                q = magnitude[i - 1, j + 1]
                r = magnitude[i + 1, j - 1]
            elif 67.5 <= angle[i, j] < 112.5:
                q = magnitude[i - 1, j]
                r = magnitude[i + 1, j]
            elif 112.5 <= angle[i, j] < 157.5:
                q = magnitude[i + 1, j + 1]
                r = magnitude[i - 1, j - 1]

            if magnitude[i, j] >= q and magnitude[i, j] >= r:
                output[i, j] = magnitude[i, j]
            else:
                output[i, j] = 0

    return output

def thresholding(img, low_thresh, high_thresh, out_name):

    strong = 255
    weak = 75

    strong_edges = (img >= high_thresh)
    weak_edges = ((img >= low_thresh) & (img < high_thresh))

    output = np.zeros_like(img, dtype=np.uint8)
    output[strong_edges] = strong
    output[weak_edges] = weak

    cv2.imwrite('%s_low.png' % out_name, (output == weak).astype(np.uint8) * 255)
    cv2.imwrite('%s_high.png' % out_name, (output == strong).astype(np.uint8) * 255)

    return output, strong, weak

def tracking(img, strong, weak, out_name):

    h, w = img.shape
    output = np.copy(img)

    for i in range(1, h - 1):
        for j in range(1, w - 1):
            if output[i, j] == weak:
                if ((output[i+1, j-1] == strong) or (output[i+1, j] == strong) or (output[i+1, j+1] == strong)
                        or (output[i, j-1] == strong) or (output[i, j+1] == strong)
                        or (output[i-1, j-1] == strong) or (output[i-1, j] == strong) or (output[i-1, j+1] == strong)):
                    output[i, j] = strong
                else:
                    output[i, j] = 0

    cv2.imwrite('%s_track.png' % out_name, output)
    return output

def edge_detection(img, low_thresh, high_thresh, out_name):

    gray = np.dot(img[...,:3], [0.2989, 0.5870, 0.1140])

    magnitude, orientation = compute_gradients(gray, out_name)
    thin_edges = NMS(magnitude, orientation)
    thresholded_img, strong, weak = thresholding(thin_edges, low_thresh, high_thresh, out_name)
    final_edges = tracking(thresholded_img, strong, weak, out_name)

    return final_edges

def __main__():

    parser = argparse.ArgumentParser(description="Run image resizing.")

    parser.add_argument('img_name', type=str, help="Path to the input image")
    parser.add_argument('out_name', type=str, help="Path to the output image")

    parser.add_argument('--low_thresh', type=int, default=50, help="Low threshold for Canny edge detection")
    parser.add_argument('--high_thresh', type=int, default=150, help="High threshold for Canny edge detection")

    args = parser.parse_args()

    img = cv2.imread(args.img_name)
    if img is None:
        print(f"Error: Image '{args.img_name}' not found.")
        return

    edge_detection(img, args.low_thresh, args.high_thresh, args.out_name)
    print("Completed!")

if __name__ == "__main__":
    __main__()
