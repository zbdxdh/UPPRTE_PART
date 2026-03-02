import cv2
import os
import numpy as np

img_path = r"D:\UPPRTE_PART\test\jie\4"
drawing = False
ix, iy = -1, -1
mask = None
img = None
save_path = os.path.join(os.path.dirname(img_path), "mask.png") 


def draw_curve(event, x, y, flags, param):
    global ix, iy, drawing, mask, img

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy = x, y
        if mask is None:
            mask = np.zeros(img.shape[:2], dtype=np.uint8)
        cv2.circle(mask, (x, y), 30, 255, -1)
        update_displays(x, y)

    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            cv2.line(mask, (ix, iy), (x, y), 255, 30)
            ix, iy = x, y
            update_displays(x, y)

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        cv2.line(mask, (ix, iy), (x, y), 255, 5)
        update_displays(x, y)
        save_mask()


def update_displays(x, y):
    img_copy = img.copy()
    if drawing:
        cv2.line(img_copy, (ix, iy), (x, y), (0, 255, 0), 5)
    cv2.imshow('image', img_copy)

    mask_display = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    cv2.imshow('Mask Preview', mask_display)

    result = cv2.bitwise_and(img, img, mask=mask)
    cv2.imshow('Masked Result', result)


def save_mask():
    if mask is not None:
        cv2.imwrite(save_path, mask)


# 主程序
if __name__ == "__main__":
    img_path = r"D:\UPPRTE_PART\test\jie\7\AOP_circle.png"

    if not os.path.exists(img_path):
        print("错误：图像文件不存在")
    else:
        img = cv2.imread(img_path)
        if img is not None:
            cv2.namedWindow('image')
            cv2.setMouseCallback('image', draw_curve)
            cv2.imshow('image', img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        else:
            print("错误：无法读取图像文件")