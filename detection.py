"""python detection.py
Prediction: Harris peaks near lettering corners and branch crossings.
DoG should detect structures across both octaves.
"""
from pathlib import Path
import csv
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "detection_results"


def gaussian(image, sigma):
    radius = int(np.ceil(3*sigma))
    x = np.arange(-radius, radius+1, dtype=np.float32)
    kernel = np.exp(-0.5*(x/sigma)**2)
    kernel /= kernel.sum()
    for axis in (0, 1):
        rows = image.swapaxes(0, axis)
        padded = np.pad(rows, ((radius, radius), (0, 0)), mode="reflect")
        result = np.zeros_like(rows)
        for i, weight in enumerate(kernel):
            result += weight * padded[i:i+len(rows)]
        image = result.swapaxes(0, axis)
    return image


def peaks(layers, index, threshold, signed):
    center = layers[index]
    scores = np.abs(center) if signed else center
    y, x = np.nonzero(scores[1:-1, 1:-1] > threshold)
    y, x = y+1, x+1
    values = center[y, x]
    is_max = np.ones(len(y), dtype=bool)
    is_min = np.ones(len(y), dtype=bool)
    for level, layer in enumerate(layers):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if level == index and dx == dy == 0:
                    continue
                neighbor = layer[y+dy, x+dx]
                is_max &= values > neighbor
                if signed:
                    is_min &= values < neighbor
    keep = (is_max | is_min) if signed else is_max
    return x[keep], y[keep], values[keep]


def harris(gray, threshold_ratio=0.01):
    smooth = gaussian(gray, 1)
    gx = (smooth[1:-1, 2:] - smooth[1:-1, :-2])/2
    gy = (smooth[2:, 1:-1] - smooth[:-2, 1:-1])/2
    a = gaussian(gx*gx, 1.5)
    b = gaussian(gx*gy, 1.5)
    c = gaussian(gy*gy, 1.5)
    response = a*c - b*b - 0.04*(a+c)**2
    x, y, r = peaks([response], 0, max(0, response.max()*threshold_ratio), False)
    return np.column_stack((x+1, y+1, r))


def sift(gray, contrast_threshold=0.012):
    base = gaussian(gray, 1.6)
    scales = 1.6 * 2**(np.arange(6)/3)
    points = []
    for octave in range(2):
        previous = base
        dogs = []
        for i in range(1, 6):
            sigma = np.sqrt(scales[i]**2 - scales[i-1]**2)
            current = gaussian(previous, float(sigma))
            dogs.append(current-previous)
            if i == 3:
                base = current[::2, ::2].copy()
            previous = current
        factor = 2**octave
        for i in range(1, 4):
            x, y, score = peaks(dogs[i-1:i+2], 1, contrast_threshold, True)
            meta = np.tile([octave, i, scales[i]*factor], (len(x), 1))
            points.append(np.column_stack((x*factor, y*factor, score, meta)))
    return np.vstack(points)


def preview(image, points, color):
    view = image.copy()
    for p in points[np.argsort(-np.abs(points[:, 2]))[:200]]:
        cv2.circle(view, (int(p[0]), int(p[1])), 4, color, 1, cv2.LINE_AA)
    return view


def main():
    OUT.mkdir(exist_ok=True)
    with (OUT/"counts.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame", "Harris", "octave0", "octave1", "SIFT"])
        for i in range(4):
            name = f"frame_{i:03}"
            path = ROOT/"globalpark_set1_3495"/(name+".jpg")
            image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)/255
            h = harris(gray)
            s = sift(gray)
            counts = np.bincount(s[:, 3].astype(int), minlength=2)
            row = [name, len(h), *counts.tolist(), len(s)]
            print(row, flush=True)
            writer.writerow(row)
            np.savetxt(OUT/(name+"_harris.csv"), h, delimiter=",", header="x,y,R", comments="", fmt=["%d","%d","%.9g"])
            np.savetxt(OUT/(name+"_sift.csv"), s, delimiter=",", header="x,y,DoG,octave,level,sigma", comments="", fmt=["%d","%d","%.9g","%d","%d","%.6f"])
            comparison = np.vstack([preview(image,h,(0,255,255)), preview(image,s,(255,255,0))])
            cv2.imencode(".jpg", comparison)[1].tofile(OUT/(name+".jpg"))


if __name__ == "__main__":
    main()
