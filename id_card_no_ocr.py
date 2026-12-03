import cv2
import numpy as np

# ---------------------------------------------------------------- 1. LOAD
img = cv2.imread("id_noisy_tilted.png", cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError("check the path")

# ---------------------------------------------------------------- 2. REMOVE SALT & PEPPER
clean = cv2.medianBlur(img, 5)

# ---------------------------------------------------------------- 3. FIND THE CARD
_, bw = cv2.threshold(clean, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
card_cnt = max(cnts, key=cv2.contourArea)
box = cv2.boxPoints(cv2.minAreaRect(card_cnt)).astype(np.float32)

# ---------------------------------------------------------------- 4. REMOVE THE TILT
def order_points(p):
    s = p.sum(axis=1); d = np.diff(p, axis=1).ravel()
    return np.array([p[np.argmin(s)], p[np.argmin(d)],
                     p[np.argmax(s)], p[np.argmax(d)]], np.float32)   # TL, TR, BR, BL

src = order_points(box)
W = int(np.linalg.norm(src[0] - src[1]))
H = int(np.linalg.norm(src[0] - src[3]))
dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
card = cv2.warpPerspective(clean, cv2.getPerspectiveTransform(src, dst), (W, H))
if card.shape[0] > card.shape[1]:
    card = cv2.rotate(card, cv2.ROTATE_90_COUNTERCLOCKWISE)

# ---------------------------------------------------------------- 5. LOCATE THE NUMBER LINE
_, txt = cv2.threshold(card, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)   # text = white
txt[:12, :] = 0; txt[-12:, :] = 0; txt[:, :12] = 0; txt[:, -12:] = 0             # remove card border
txt = cv2.morphologyEx(txt, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

line = cv2.dilate(txt, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 5)))       # merge chars of a line
cnts, _ = cv2.findContours(line, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
boxes = [cv2.boundingRect(c) for c in cnts]
boxes = [b for b in boxes if b[2] > 200 and b[3] > 25]
x, y, w, h = max(boxes, key=lambda b: b[1])                  # lowest long line = the ID number
digits_img = txt[y:y + h, x:x + w]                           # white digits on black (un-dilated)

# ---------------------------------------------------------------- 6. SEGMENT EACH DIGIT (connected components)
n, labels, stats, _ = cv2.connectedComponentsWithStats(digits_img)
blobs = [stats[i][:4] for i in range(1, n) if stats[i][3] > 0.6 * h]    # keep tall blobs only
blobs.sort(key=lambda s: s[0])                                           # left -> right (x)

# touching digits end up as ONE wide blob -> split it where the vertical ink profile is lowest
single_w = np.median([b[2] for b in blobs])                              # typical width of one digit
chars = []                                                               # list of (x, y, w, h)
for bx, by, bw_, bh in blobs:
    k = int(round(bw_ / single_w))                                       # how many digits are stuck together
    if k <= 1:
        chars.append((bx, by, bw_, bh)); continue
    profile = (digits_img[by:by + bh, bx:bx + bw_] > 0).sum(axis=0)      # ink per column
    cuts = [0]
    for j in range(1, k):
        c = int(bw_ * j / k)                                             # equal-split guess
        lo, hi = max(c - 5, 1), min(c + 5, bw_ - 1)
        cuts.append(lo + int(np.argmin(profile[lo:hi])))                 # refine to the thinnest column
    cuts.append(bw_)
    for a, b in zip(cuts[:-1], cuts[1:]):
        chars.append((bx + a, by, b - a, bh))

# ---------------------------------------------------------------- 7. TEMPLATES for 0-9 (same font as the card)
def make_template(d):
    c = np.zeros((90, 70), np.uint8)
    cv2.putText(c, str(d), (5, 70), cv2.FONT_HERSHEY_SIMPLEX, 2.2, 255, 5)
    x0, y0, w0, h0 = cv2.boundingRect(c)                    # crop tight around the digit
    return cv2.resize(c[y0:y0 + h0, x0:x0 + w0], (30, 50))

templates = {d: make_template(d) for d in range(10)}

# ---------------------------------------------------------------- 8. RECOGNISE (template matching)
number = ""
for cx, cy, cw, ch in chars:
    glyph = cv2.resize(digits_img[cy:cy + ch, cx:cx + cw], (30, 50))          # same size as templates
    scores = {d: cv2.matchTemplate(glyph, t, cv2.TM_CCOEFF_NORMED)[0][0]      # 1x1 result: same size
              for d, t in templates.items()}
    number += str(max(scores, key=scores.get))                                 # best-scoring digit

print("ID number:", number)

# ---------------------------------------------------------------- 9. DRAW RESULT (optional)
vis = cv2.cvtColor(card, cv2.COLOR_GRAY2BGR)
for cx, cy, cw, ch in chars:
    cv2.rectangle(vis, (x + cx, y + cy), (x + cx + cw, y + cy + ch), (0, 200, 0), 2)
cv2.putText(vis, number, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
cv2.imwrite("out_result.png", vis)
