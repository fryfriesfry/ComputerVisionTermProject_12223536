"""Set 1 panorama. Run python panorama.py --harris or --sift."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import detection

ROOT = Path(__file__).resolve().parent
TAU = 2*np.pi


def describe(gray, points, flags=""):
    smooth = detection.gaussian(gray, 1)
    gx = (np.roll(smooth, -1, 1) - np.roll(smooth, 1, 1))/2
    gy = (np.roll(smooth, -1, 0) - np.roll(smooth, 1, 0))/2
    x, y = points[:, :2].astype(int).T
    valid = (x >= 13) & (x < gray.shape[1]-13) & (y >= 13) & (y < gray.shape[0]-13)
    scales = points[:,5]/2 if "s" in flags else np.ones(len(x))
    edge = np.ceil(11*scales)+2
    valid &= (x>=edge)&(y>=edge)&(x<gray.shape[1]-edge)&(y<gray.shape[0]-edge)
    xy = np.column_stack((x[valid], y[valid]))
    v, u = np.mgrid[:16, :16]
    cells = (v//4*4 + u//4)*8
    u, v = u-7.5, v-7.5
    descriptors = []
    weights = np.exp(-(u*u+v*v)/128) if "w" in flags else 1
    for (px, py),scale in zip(xy,scales[valid]):
        area = np.s_[py-8:py+8, px-8:px+8]
        a, b = gx[area], gy[area]
        bins = np.rint(np.arctan2(b, a)*36/TAU).astype(int)%36
        hist = np.bincount(bins.ravel(), np.hypot(a,b).ravel(), minlength=36)
        theta = hist.argmax()*TAU/36
        c, s = np.cos(theta), np.sin(theta)
        # Round half pixels consistently at zero rotation.
        sx = px + np.floor(scale*(c*u-s*v)+0.5).astype(int)
        sy = py + np.floor(scale*(s*u+c*v)+0.5).astype(int)
        a, b = gx[sy, sx], gy[sy, sx]
        bins = np.rint((np.arctan2(b,a)-theta)*8/TAU).astype(int)%8
        descriptors.append(np.bincount((cells+bins).ravel(), (weights*np.hypot(a,b)).ravel(), minlength=128))
    vectors = np.asarray(descriptors).reshape(-1,128)
    norms = np.linalg.norm(vectors, axis=1)
    ok = norms > 0
    unit = vectors[ok]/norms[ok,None]
    if "c" in flags:
        unit = np.minimum(unit,0.2)
        unit /= np.linalg.norm(unit,axis=1,keepdims=True)
    return xy[ok], unit


def match(left, right, ratio=0.75):
    p, a = left
    q, b = right
    if min(len(a), len(b)) < 2:
        raise ValueError("Insufficient descriptors")
    pairs = []
    for start in range(0, len(a), 256):
        distances = np.maximum(0, 2-2*(a[start:start+256] @ b.T))
        first = distances.argmin(axis=1)
        best, second = np.partition(distances, 1, axis=1)[:, :2].T
        ids = np.arange(len(best)) if ratio is None else np.flatnonzero(best < ratio**2 * second)
        pairs.append(np.column_stack((p[start+ids], q[first[ids]])))
    return np.vstack(pairs).astype(float)


def project(H, xy):
    homogeneous = xy @ H[:, :2].T + H[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return homogeneous[:, :2]/homogeneous[:, 2:3]


def normalize(xy):
    center = xy.mean(axis=0)
    scale = np.sqrt(2)/max(1e-12, np.linalg.norm(xy-center, axis=1).mean())
    T = np.array([[scale,0,-center[0]*scale],[0,scale,-center[1]*scale],[0,0,1]])
    return (xy-center)*scale, T


def dlt(p, q, normalized=True):
    src, A = normalize(p) if normalized else (p, np.eye(3))
    dst, B = normalize(q) if normalized else (q, np.eye(3))
    rows = np.column_stack((src, np.ones(len(p))))
    zeros = np.zeros_like(rows)
    system = np.vstack((np.hstack((rows, zeros, -dst[:, :1]*rows)),
                        np.hstack((zeros, rows, -dst[:, 1:]*rows))))
    _, singular, vt = np.linalg.svd(system, full_matrices=len(p)==4)
    if singular[7] < 1e-10:
        raise ValueError("Degenerate sample")
    H = np.linalg.solve(B, vt[-1].reshape(3,3) @ A)
    if abs(H[2,2]) < 1e-10 or abs(np.linalg.det(H)) < 1e-12:
        raise ValueError("Singular transform")
    return H/H[2,2]


class WeakConsensus(ValueError):
    def __init__(self, mask, candidate):
        super().__init__("Weak consensus")
        self.mask = mask
        self.candidate = candidate


def ransac(matches, seed):
    p, q = matches[:, :2], matches[:, 2:]
    rng = np.random.default_rng(seed)
    best = np.zeros(len(p), dtype=bool)
    candidate = None
    for _ in range(2000):
        ids = rng.choice(len(p), 4, replace=False)
        try:
            model = dlt(p[ids], q[ids])
        except (ValueError, np.linalg.LinAlgError):
            continue
        mask = np.linalg.norm(project(model,p)-q, axis=1) <= 3
        if mask.sum() > best.sum():
            best = mask
            candidate = model
    if best.sum() < 8:
        raise WeakConsensus(best, candidate)
    for _ in range(5):
        H = dlt(p[best], q[best])
        errors = np.linalg.norm(project(H,p)-q, axis=1)
        mask = errors <= 3
        if mask.sum() < 8:
            raise ValueError("Refit failed")
        if np.array_equal(mask,best):
            break
        best = mask
    return H, mask, errors


def chain(pairwise, ref, shape):
    transforms = [np.eye(3) for _ in range(len(pairwise)+1)]
    for i in range(ref-1,-1,-1):
        transforms[i] = transforms[i+1] @ pairwise[i]
    for i in range(ref+1,len(transforms)):
        transforms[i] = transforms[i-1] @ np.linalg.inv(pairwise[i-1])
    h,w = shape[:2]
    corners = np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
    for H in transforms:
        z = corners @ H[2,:2]+H[2,2]
        if z.min() <= 1e-9 and z.max() >= -1e-9:
            raise ValueError("Unbounded reference plane")
    xy = np.vstack([project(H,corners) for H in transforms])
    low = xy.min(axis=0)
    span = xy.max(axis=0)-low
    # One shared similarity maps the entire plane to the output grid.
    scale = min(1.,4093./max(span))
    width,height = np.minimum(4096,np.ceil(span*scale).astype(int)+3)
    T = np.array([[scale,0,1-scale*low[0]],[0,scale,1-scale*low[1]],[0,0,1]])
    return [T @ H for H in transforms], (int(height),int(width))


def warp(image, H, shape, mode):
    h,w = image.shape[:2]
    canvas = np.zeros((*shape,3),np.uint8)
    weight = np.zeros(shape,np.float32)
    forward = mode == "forward"
    matrix = H if forward else np.linalg.inv(H)
    rows,cols = (h,w) if forward else shape
    for start in range(0,rows,96):
        y,x = np.mgrid[start:min(rows,start+96), :cols]
        points = np.column_stack((x.ravel(),y.ravel()))
        a,b = project(matrix,points).T
        if forward:
            X,Y = np.rint(a).astype(int), np.rint(b).astype(int)
            u,v = x.ravel(),y.ravel()
            pixels = image[v,u]
        else:
            ok = (a>=0)&(a<=w-1)&(b>=0)&(b<=h-1)
            X,Y = x.ravel()[ok],y.ravel()[ok]
            u,v = a[ok],b[ok]
            if mode == "nearest":
                pixels = image[np.rint(v).astype(int),np.rint(u).astype(int)]
            else:
                i,j = u.astype(int),v.astype(int)
                k,l = np.minimum(i+1,w-1),np.minimum(j+1,h-1)
                dx,dy = (u-i)[:,None],(v-j)[:,None]
                top = (1-dx)*image[j,i]+dx*image[j,k]
                bottom = (1-dx)*image[l,i]+dx*image[l,k]
                pixels = np.rint((1-dy)*top+dy*bottom)
        canvas[Y,X] = pixels
        weight[Y,X] = np.minimum.reduce([u+1,w-u,v+1,h-v])
    return canvas,weight


def save(path, image):
    success, data = cv2.imencode(path.suffix,image)
    if not success:
        raise IOError(path)
    data.tofile(path)


def blend(images, transforms, shape, mode, out):
    total = np.zeros(shape,np.float32)
    result = np.zeros((*shape,3),np.float32)
    for i,(image,H) in enumerate(zip(images,transforms)):
        layer,weight = warp(image,H,shape,mode)
        total += weight
        alpha = np.divide(weight,total,out=np.zeros_like(weight),where=total>0)
        result += alpha[:,:,None]*(layer-result)
        if mode == "bilinear":
            save(out/f"alpha_{i}.png",np.rint(255*alpha).astype(np.uint8))
            save(out/f"warp_{i}.jpg",layer)
    pixels = np.rint(result).clip(0,255).astype(np.uint8)
    save(out/f"{mode}.png",pixels)
    if mode == "bilinear":
        save(out/"preview.jpg", pixels[::3,::3])
        save(out/"panorama.png",pixels)
    return total>0


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    for name in ("harris","sift"):
        group.add_argument("--"+name, action="store_const", const=name, dest="detector")
    name = parser.parse_args().detector
    detect = detection.harris if name=="harris" else detection.sift
    out = ROOT/"planar_results"/name
    out.mkdir(parents=True,exist_ok=True)
    images,features,models = [],[],[]
    stats = dict(detector=name, reference=1, frames=[], pairs=[])
    for i in range(4):
        path = ROOT/"globalpark_set1_3495"/f"frame_{i:03}.jpg"
        image = cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY).astype(np.float32)/255
        points = detect(gray)
        xy,vectors = describe(gray,points)
        assert vectors.shape[1]==128 and np.allclose(np.linalg.norm(vectors,axis=1),1)
        images.append(image)
        features.append((xy,vectors))
        stats["frames"].append(dict(detected=len(points),described=len(xy)))
    for i in range(3):
        pairs = match(features[i],features[i+1])
        H,mask,errors = ransac(pairs,42+i)
        models.append(H)
        row = dict(pair=[i,i+1],matches=len(pairs),inliers=int(mask.sum()),
                   median_px=float(np.median(errors[mask])),H=H.tolist())
        print(row,flush=True)
        stats["pairs"].append(row)
        np.savetxt(out/f"pair_{i}.csv", np.column_stack((pairs,mask,errors)),
                   delimiter=",",header="x,y,x_next,y_next,inlier,error_px",comments="")
        view = np.hstack(images[i:i+2])
        good = pairs[mask].astype(int)
        for x,y,u,v in good[np.linspace(0,len(good)-1,min(35,len(good)),dtype=int)]:
            cv2.line(view,(x,y),(u+images[i].shape[1],v),(0,255,255),1,cv2.LINE_AA)
        save(out/f"pair_{i}.jpg",view)
    transforms,shape = chain(models,1,images[0].shape)
    stats["projection"] = "planar"
    stats["to_canvas"] = [H.tolist() for H in transforms]
    stats["output_scale"] = float(transforms[1][0,0])
    stats["blend"] = "linear alpha, distance to source borders"
    stats["height_width"] = shape
    valid = blend(images,transforms,shape,"bilinear",out)
    forward = blend(images,transforms,shape,"forward",out)
    blend(images,transforms,shape,"nearest",out)
    stats["forward_missing"] = int((valid & ~forward).sum())
    stats["coverage"] = int(valid.sum())
    print(stats["frames"],shape,stats["forward_missing"],stats["coverage"])
    (out/"stats.json").write_text(json.dumps(stats,indent=2),encoding="utf8")


if __name__ == "__main__":
    main()





