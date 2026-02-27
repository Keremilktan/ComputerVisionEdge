import cv2
import numpy as np
import argparse


def smooth(im):
    kernel_size = 3
    pad = kernel_size
    h, w, channels = im.shape

    smoothed_img = np.zeros_like(im)
    padded_img = np.pad(im, ((pad, pad), (pad, pad), (0, 0)), mode='constant', constant_values=0)

    for i in range(h):
        for j in range(w):
            for c in range(channels):
                smoothed_img[i, j, c] = np.mean(padded_img[i:i+kernel_size, j:j+kernel_size, c])

    return smoothed_img


def nn_interpolate(im, c, h, w):

    h_old, w_old, _ = im.shape
    h = min(max(0, round(h)), h_old - 1)
    w = min(max(0, round(w)), w_old - 1)
    return im[h, w, c]


def nn_resize(im, h_new, w_new, out_name):

    h_old, w_old, channels = im.shape
    new_img = np.zeros((h_new, w_new, channels), dtype=np.uint8)

    for i in range(h_new):
        for j in range(w_new):
            old_h = (i / h_new) * h_old
            old_w = (j / w_new) * w_old
            for c in range(channels):
                new_img[i, j, c] = nn_interpolate(im, c, old_h, old_w)

    cv2.imwrite(f"{out_name}_nn.jpg", new_img)
    return new_img


def bilinear_interpolate(im, c, h, w):

    h_old, w_old, _ = im.shape
    h = np.clip(h, 0, h_old - 1)
    w = np.clip(w, 0, w_old - 1)

    h0, h1 = int(np.floor(h)), min(int(np.ceil(h)), h_old - 1)
    w0, w1 = int(np.floor(w)), min(int(np.ceil(w)), w_old - 1)

    A = im[h0, w0, c]
    B = im[h0, w1, c]
    C = im[h1, w0, c]
    D = im[h1, w1, c]

    dx = w - w0
    dy = h - h0

    top = A * (1 - dx) + B * dx
    bottom = C * (1 - dx) + D * dx
    return top * (1 - dy) + bottom * dy


def bilinear_resize(im, h_new, w_new, out_name):

    h_old, w_old, channels = im.shape
    new_img = np.zeros((h_new, w_new, channels), dtype=np.uint8)

    for i in range(h_new):
        for j in range(w_new):
            old_h = (i / h_new) * h_old
            old_w = (j / w_new) * w_old
            for c in range(channels):
                new_img[i, j, c] = bilinear_interpolate(im, c, old_h, old_w)

    cv2.imwrite(f"{out_name}_bilinear.jpg", new_img)
    return new_img


def __main__():

    parser = argparse.ArgumentParser(description="Run image resizing.")

    parser.add_argument('img_name', type=str, help="Path to the input image")
    parser.add_argument('out_name', type=str, help="Path to the output image")
    parser.add_argument('--width', type=int, default=None, help="Width of the resized image")
    parser.add_argument('--height', type=int, default=None, help="Height of the resized image")
    parser.add_argument('--resize_method', type=str, choices=['nn', 'bilinear'], default='nn', help="Resizing method to use")

    args = parser.parse_args()

    img = cv2.imread(args.img_name)
    if img is None:
        print("Error: Image not found!")
        return

    if args.width and args.height:
        if args.resize_method == 'nn':
            resized_img = nn_resize(img, args.height, args.width, args.out_name)
            print("Resized image using Nearest-Neighbor interpolation.")
        elif args.resize_method == 'bilinear':
            resized_img = bilinear_resize(img, args.height, args.width, args.out_name)
            print("Resized image using Bilinear interpolation.")


if __name__ == "__main__":
    __main__()
