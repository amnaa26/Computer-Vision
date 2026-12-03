import cv2
import numpy as np

# 1. LOAD
img = cv2.imread("id_noisy_tilted.png", cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError("check the path")

# 2. REMOVE SALT & PEPPER (median filter)
clean = cv2.medianBlur(img, 5)

# 3. FIND THE CARD (Otsu, closing, largest contour, minAreaRect)
_, bw = cv2.threshold(clean, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
card_cnt = max(cnts, key=cv2.contourArea)
box = cv2.boxPoints(cv2.minAreaRect(card_cnt)).astype(np.float32)

# 4. REMOVE TILT (perspective warp)
def order_points(p):
    s = p.sum(axis=1); d = np.diff(p, axis=1).ravel()
    return np.array([p[np.argmin(s)], p[np.argmin(d)], p[np.argmax(s)], p[np.argmax(d)]], np.float32)

src = order_points(box)
W = int(np.linalg.norm(src[0] - src[1])); H = int(np.linalg.norm(src[0] - src[3]))
dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
Mp = cv2.getPerspectiveTransform(src, dst)
card = cv2.warpPerspective(clean, Mp, (W, H))
rotated = card.shape[0] > card.shape[1]
if rotated:
    card = cv2.rotate(card, cv2.ROTATE_90_COUNTERCLOCKWISE)

# 5. LOCATE THE NUMBER BOX (threshold, open, wide dilate, contours)
_, txt = cv2.threshold(card, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
txt[:12, :] = 0; txt[-12:, :] = 0; txt[:, :12] = 0; txt[:, -12:] = 0     # ignore the card border
txt = cv2.morphologyEx(txt, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
line = cv2.dilate(txt, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 5)))
cnts, _ = cv2.findContours(line, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
boxes = [cv2.boundingRect(c) for c in cnts]
boxes = [b for b in boxes if b[2] > 200 and b[3] > 25]
x, y, w, h = max(boxes, key=lambda b: b[1])                              # lowest long line = ID number

# 6. HIGHLIGHT + RETRIEVE
card_vis = cv2.cvtColor(card, cv2.COLOR_GRAY2BGR)
cv2.rectangle(card_vis, (x - 6, y - 6), (x + w + 6, y + h + 6), (0, 0, 255), 3)   # highlight on straight card
number_crop = card[max(y - 6, 0): y + h + 6, max(x - 6, 0): x + w + 6]            # retrieved number region

# bonus: draw the same box on the ORIGINAL tilted image (inverse of the warp)
pts = np.float32([[x-6, y-6], [x+w+6, y-6], [x+w+6, y+h+6], [x-6, y+h+6]]).reshape(-1, 1, 2)
if rotated:                                    # undo the 90-degree turn first
    pts = np.float32([[p[0][1], card.shape[1] - 1 - p[0][0]] for p in pts]).reshape(-1, 1, 2)
orig_pts = cv2.perspectiveTransform(pts, np.linalg.inv(Mp)).astype(np.int32)
orig_vis = cv2.cvtColor(clean, cv2.COLOR_GRAY2BGR)
cv2.polylines(orig_vis, [orig_pts], True, (0, 0, 255), 3)

cv2.imwrite("box_straight.png", card_vis)
cv2.imwrite("box_original.png", orig_vis)
cv2.imwrite("number_crop.png", number_crop)
print("number box (x, y, w, h):", x, y, w, h)
