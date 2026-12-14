import argparse
import csv
import json
import math
from pathlib import Path
import cv2
import numpy as np
import detection as d
import panorama as p
import test_pairs as test

root = Path(__file__).resolve().parent
base = root/'experiments'
src = root/'globalpark_set1_3495'


def read(path):
    return cv2.imdecode(np.fromfile(path,np.uint8),1)


def gray(img):
    return cv2.cvtColor(img,cv2.COLOR_BGR2GRAY).astype(np.float32)/255


def table(name,rows):
    with (out/(name+'.csv')).open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    if name == 'results':
        print(name,len(rows),rows[0],rows[-1],flush=True)


def draw(name,a,b,pairs,ok):
    image = np.zeros((max(len(a),len(b)),a.shape[1]+b.shape[1],3),np.uint8)
    image[:len(a),:a.shape[1]] = a
    image[:len(b),a.shape[1]:] = b
    for idx in np.linspace(0,len(pairs)-1,min(len(pairs),45),dtype=int):
        x,y,u,v = pairs[idx].astype(int)
        cv2.line(image,(x,y),(u+a.shape[1],v),(0,255,0) if ok[idx] else (0,0,255),1)
    p.save(out/(name+'.jpg'),image)


def features(img,method='harris',limit=None):
    g = gray(img)
    points = getattr(d,method)(g)
    if limit:
        points = points[np.argsort(-abs(points[:,2]))[:limit]]
    return p.describe(g,points)


def adjacent(images,method='harris'):
    previous = features(images[0],method)
    for i,img in enumerate(images[1:]):
        current = features(img,method)
        yield i,previous,current
        previous = current


def e1(real):
    rows = []
    for method in (['harris','sift'] if real else ['sift']):
        if real:
            for i,a,b in adjacent(images,method):
                pairs = p.match(a,b)
                H,ok,err = p.ransac(pairs,42+i)
                draw(method+str(i),images[i],images[i+1],pairs,ok)
                rows.append(dict(method=method,case=f'{i}-{i+1}',metric='inlier_proxy',matches=len(ok),correct=ok.sum(),precision=ok.mean()))
        trials = [('scale'+str(f),*test.downscaled_copy(gray(images[0]),f)) for f in (1.5,2,3)]
        if not real:
            trials.extend([('rot'+str(f),*test.rotated_copy(gray(images[0]),f)) for f in (15,30,90)])
        data = [('original',gray(images[0]),None)]+trials
        detected = [getattr(d,method)(g) for _,g,_ in data]
        variants = {'lecture':''} if real else {'lecture':'','scale':'s','scale_weight':'sw','final':'swc','minus_scale':'wc','minus_weight':'sc','minus_clip':'sw'}
        for label,flags in variants.items():
            vectors = [p.describe(g,pts,flags) for (_,g,_),pts in zip(data,detected)]
            for (case,g,T),other in zip(trials,vectors[1:]):
                pairs = p.match(vectors[0],other)
                ids = np.arange(len(pairs))
                ok = test.correct_matches(pairs[:,:2],pairs[:,2:],np.column_stack((ids,ids)),T)
                rows.append(dict(method=method if real else label,case=case,metric='known_2px',matches=len(ok),correct=ok.sum(),precision=ok.mean() if len(ok) else 'NA'))
                target = cv2.cvtColor((g*255).astype(np.uint8),cv2.COLOR_GRAY2BGR)
                draw(method+label+case,images[0],target,pairs,ok)
    table('results',rows)

def consensus(pairs,seed,steps,tau):
    rng = np.random.default_rng(seed)
    p0,p1 = pairs[:,:2],pairs[:,2:]
    best = np.zeros(len(pairs),bool)
    found = 0
    for n in range(steps):
        ids = rng.choice(len(pairs),4,replace=False)
        try:
            H = p.dlt(p0[ids],p1[ids])
        except (ValueError,np.linalg.LinAlgError):
            continue
        mask = np.linalg.norm(p.project(H,p0)-p1,axis=1)<=tau
        if mask.sum()>best.sum():
            best = mask
            found = n+1
    if best.sum()>=5:
        H = p.dlt(p0[best],p1[best])
        best = np.linalg.norm(p.project(H,p0)-p1,axis=1)<=tau
    return best,found


def e2():
    rows = []
    for i,a,b in adjacent(images):
        for ratio in (None,.6,.75,.9):
            pairs = p.match(a,b,ratio)
            mask,step = consensus(pairs,42+i,2000,3)
            w = float(mask.mean())
            needed = 1 if w==1 else math.ceil(math.log(.01)/math.log1p(-w**4)) if w else 'inf'
            rows.append(dict(pair=i,ratio=ratio or 'off',matches=len(mask),inliers=mask.sum(),fraction=w,estimated99=needed,best_at=step))
            draw(f'{i}_{ratio}',images[i],images[i+1],pairs,mask)
    table('results',rows)


def e4():
    rows,raw = [],[]
    for i,a,b in adjacent(images):
        pairs = p.match(a,b)
        for steps in (20,100,500):
            for tau in (1,3,10):
                counts = []
                for seed in range(10):
                    ok,_ = consensus(pairs,seed,steps,tau)
                    counts.append(ok.sum())
                    raw.append(dict(pair=i,steps=steps,tau=tau,seed=seed,inliers=ok.sum()))
                rows.append(dict(pair=i,steps=steps,tau=tau,mean=np.mean(counts),variance=np.var(counts,ddof=1)))
                draw(f'{i}_{steps}_{tau}',images[i],images[i+1],pairs,ok)
    table('runs',raw)
    table('results',rows)


def models():
    return [p.ransac(p.match(a,b),42+i)[0] for i,a,b in adjacent(images)]


def e5():
    transforms,shape = p.chain(models(),1,images[0].shape)
    rows = []
    coverage = {}
    for mode in ('bilinear','nearest','forward'):
        coverage[mode] = p.blend(images,transforms,shape,mode,out)
        for i,(image,H) in enumerate(zip(images,transforms)):
            layer,weights = p.warp(image,H,shape,mode)
            key = mode+str(i)
            coverage[key] = weights>0
            p.save(out/(key+'.jpg'),layer)
        for index in ['0','1','2','3','']:
            valid = coverage['bilinear'+index]
            holes = valid & ~coverage[mode+index]
            rows.append(dict(mode=mode,frame=index or 'union',valid=valid.sum(),holes=holes.sum()))
            p.save(out/(mode+index+'_holes.png'),holes.astype(np.uint8)*255)
    table('results',rows)


def e6():
    transforms,shape = p.chain(models(),1,images[0].shape)
    layers = [p.warp(im,H,shape,'bilinear') for im,H in zip(images,transforms)]
    rows = []
    for i in range(3):
        a,wa = layers[i]
        b,wb = layers[i+1]
        overlap = (wa>0)&(wb>0)
        y,x = np.where(overlap)
        start = overlap.argmax(axis=1)[y]
        end = shape[1]-1-overlap[:,::-1].argmax(axis=1)[y]
        delta = x-(start+end)/2
        diff = np.abs(a[y,x].astype(float)-b[y,x]).mean(axis=1)
        crops = []
        for width in (0,10,50,200,'full'):
            band = np.maximum(1,end-start) if width=='full' else width
            alpha = (delta<=0).astype(float) if width==0 else np.clip(.5-delta/band,0,1)
            result = np.where((wa>0)[:,:,None],a,b)
            result[y,x] = np.rint(alpha[:,None]*a[y,x]+(1-alpha[:,None])*b[y,x])
            near = (delta>=0)&(delta<1)
            col,row = x[near],y[near]
            jump = np.abs(result[row,col+1].astype(float)-result[row,col-1]).mean()
            rows.append(dict(pair=i,width=width,jump=jump,ghost_proxy=np.mean(4*alpha*(1-alpha)*diff)))
            p.save(out/f'{i}_{width}.png',result)
            cx,cy = int(np.median(x)),int(np.median(y))
            crop = result[cy-110:cy+110,cx-150:cx+150].copy()
            cv2.putText(crop,str(width),(5,22),0,.6,(0,255,255),2)
            crops.append(crop)
        p.save(out/f'compare{i}.jpg',np.vstack(crops))
    table('results',rows)

def e7():
    intervals = (5,15,30,60)
    folders = {k:out/str(k) for k in intervals}
    for folder in folders.values():
        folder.mkdir(exist_ok=True)
    capture = cv2.VideoCapture(str(root/'Visionterm_Set1.MOV'))
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    assert count==323
    descriptors = {}
    samples = {}
    # Intermediate keyframes shared only by the drift reference.
    anchors = [0,77,154,231]
    for i in range(count):
        if not capture.grab():
            raise IOError(i)
        if i%5 and i not in anchors:
            continue
        ok,frame = capture.retrieve()
        if not ok:
            raise IOError(i)
        img = np.rint(frame.reshape(720,3,1280,3,3).mean((1,3))).astype(np.uint8)
        for k in intervals:
            if i%k==0:
                p.save(folders[k]/f'{i:03}.png',img)
        descriptors[i] = features(img,limit=1200)
        samples[i] = img[::4,::4].copy()
        if i%50==0:
            print('decoded',i,flush=True)
    capture.release()
    cache = {}
    def edge(i,j):
        if (i,j) not in cache:
            pairs = p.match(descriptors[i],descriptors[j])
            ok,_ = consensus(pairs,42,300,3)
            if ok.sum()<8:
                raise ValueError((i,j,ok.sum()))
            H = p.dlt(pairs[ok,:2],pairs[ok,2:])
            cache[i,j] = H,ok.sum(),pairs,ok
        return cache[i,j]
    def route(indices):
        H = np.eye(3)
        for i,j in zip(indices,indices[1:]):
            H = edge(i,j)[0] @ H
        return H
    # Close the path in the last image. Avoid projecting off to infinity
    # in the first camera by composing matrices before perspective division.
    grid = np.mgrid[100:701:100,100:1201:100].reshape(2,-1)[::-1].T
    def drift(H,last):
        reference = route(anchors+[last])
        returned = p.project(H @ np.linalg.inv(reference),grid)
        return np.linalg.norm(returned-grid,axis=1).mean()
    rows,raw = [],[]
    for k in intervals:
        indices = list(range(0,count,k))
        counts = []
        for i,j in zip(indices,indices[1:]):
            H,n,pairs,ok = edge(i,j)
            raw.append(dict(interval=k,start=i,end=j,inliers=n,matches=len(ok)))
            counts.append(n)
            if i==0:
                draw(f'interval{k}',samples[i],samples[j],pairs/4,ok)
        rows.append(dict(interval=k,pairs=len(counts),mean=np.mean(counts),last=indices[-1],
                         last_cycle_px=drift(route(indices),indices[-1]),
                         common300_px=drift(route(list(range(0,301,k))),300)))
        print(rows[-1],flush=True)
    table('pairs',raw)
    table('results',rows)


def e8():
    Hs = models()
    rows = []
    for ref in (0,1):
        try:
            transforms,shape = p.chain(Hs,ref,images[0].shape)
        except ValueError as exc:
            if str(exc) != "Unbounded reference plane":
                raise
            rows.append(dict(plane_size="unbounded",plane_first=1.0,plane_last="unbounded",
                             reference=ref,height="",width="",area="",first_ratio="",last_ratio=""))
            continue
        folder = out/str(ref)
        folder.mkdir(exist_ok=True)
        p.blend(images,transforms,shape,'bilinear',folder)
        areas = []
        for i in (0,3):
            _,weights = p.warp(images[i],transforms[i],shape,'bilinear')
            areas.append(np.mean(weights>0)*weights.size/images[i].shape[0]/images[i].shape[1])
        to_plane = np.linalg.inv(transforms[ref])
        corners = np.array([[0,0],[1279,0],[1279,719],[0,719]])
        polygons,plane_areas = [],[]
        for mapping in transforms:
            H = to_plane @ mapping
            z = corners @ H[2,:2]+H[2,2]
            if z.min()<=0<=z.max():
                plane_areas.append('unbounded')
                continue
            polygon = p.project(H,corners)
            polygons.append(polygon)
            x,y = polygon.T
            plane_areas.append(abs(x@np.roll(y,1)-y@np.roll(x,1))/(2*1279*719))
        plane_size = 'unbounded'
        if len(polygons)==4:
            all_xy = np.vstack(polygons)
            dims = np.ceil(all_xy.max(axis=0))-np.floor(all_xy.min(axis=0))+1
            plane_size = f'{int(dims[0])}x{int(dims[1])}'
        rows.append(dict(plane_size=plane_size,plane_first=plane_areas[0],plane_last=plane_areas[-1],reference=ref,height=shape[0],width=shape[1],area=shape[0]*shape[1],
                         first_ratio=areas[0],last_ratio=areas[1]))
    table('results',rows)


def evaluate_set2(H, frames):
    # Point IDs in checkpoints_set2.json: sign 1-3, background 4-5.
    manual = json.loads((root/'checkpoints_set2.json').read_text(encoding='utf-8-sig'))
    points = np.asarray(manual['0-1'], dtype=float)
    bounds = [size for frame in frames for size in frame.shape[1::-1]]
    if points.shape != (5,4) or not np.all((points >= 0) & (points < bounds)):
        raise ValueError('Expected five valid Set 2 checkpoint pairs')
    dx = np.abs(points[:,2] - points[:,0])
    errors = np.linalg.norm(p.project(H,points[:,:2])-points[:,2:],axis=1)
    table('checkpoints', [
        dict(point=i+1,region='sign' if i<3 else 'background',
             x=x,y=y,u=u,v=v,abs_dx_px=dx[i],reprojection_error_px=errors[i])
        for i,(x,y,u,v) in enumerate(points)])
    return dict(sign_mean_dx_px=dx[:3].mean(),background_mean_dx_px=dx[3:].mean(),
                mean_reprojection_error_px=errors.mean())


def e9():
    frames = [read(root/'globalpark_set2_3496'/f'frame_{i:03}.jpg') for i in (0,1)]
    pairs = p.match(*[features(img) for img in frames])
    try:
        H,ok,errors = p.ransac(pairs,42)
    except p.WeakConsensus as failure:
        ok = failure.mask
        draw('matches',*frames,pairs,ok)
        np.savetxt(out/'candidates.csv',np.column_stack((pairs,ok)),delimiter=',',
                   header='x,y,u,v,consensus',comments='')
        # Diagnose the original four-point model without refitting or stitching it.
        metrics = {}
        if failure.candidate is not None:
            np.savetxt(out/'rejected_H.csv',failure.candidate,delimiter=',')
            metrics = evaluate_set2(failure.candidate,frames)
        table('results',[dict(status='weak_consensus',matches=len(pairs),
                              best_consensus=int(ok.sum()),required=8,
                              unique_targets=len(np.unique(pairs[ok,2:],axis=0)),**metrics)])
        return
    draw('matches',*frames,pairs,ok)
    metrics = evaluate_set2(H,frames)
    transforms,shape = p.chain([H],1,frames[0].shape)
    p.blend(frames,transforms,shape,'bilinear',out)
    a,wa = p.warp(frames[0],transforms[0],shape,'bilinear')
    b,wb = p.warp(frames[1],transforms[1],shape,'bilinear')
    overlap = (wa>0)&(wb>0)
    diff = np.abs(a.astype(float)-b).mean(axis=2)
    p.save(out/'difference.png',np.clip(diff*3*overlap,0,255).astype(np.uint8))
    np.savetxt(out/'residual.csv',np.column_stack((pairs,ok,errors)),delimiter=',',header='x,y,u,v,inlier,error',comments='')
    rows = []
    for label,region in [('all',overlap),('upper',overlap[:shape[0]//3]),('middle',overlap[shape[0]//3:2*shape[0]//3]),('lower',overlap[2*shape[0]//3:])]:
        start = {'all':0,'upper':0,'middle':shape[0]//3,'lower':2*shape[0]//3}[label]
        values = diff[start:start+len(region)][region]
        rows.append(dict(region=label,matches=len(ok),inliers=ok.sum(),median_px=np.median(errors[ok]),
                         overlap=values.size,mean_abs=values.mean() if values.size else 'NA',
                         p90=np.percentile(values,90) if values.size else 'NA',**metrics))
    np.savetxt(out/'H.csv',H,delimiter=',')
    print('inlier bounds',pairs[ok].min(axis=0),pairs[ok].max(axis=0),'unique targets',len(np.unique(pairs[ok,2:],axis=0)))
    table('results',rows)


def e3():
    manual = json.loads((root/'checkpoints.json').read_text(encoding='utf-8-sig'))
    rows, details, crops = [], [], []
    for i,a,b in adjacent(images):
        key = f'{i}-{i+1}'
        checks = np.asarray(manual[key], dtype=float)
        if checks.shape != (5,4) or not np.all((checks>=0)&(checks<[1280,720,1280,720])):
            raise ValueError(key)
        for n,check in enumerate(checks):
            tiles = []
            for side,(x,y) in enumerate(check.reshape(2,2).astype(int)):
                frame = images[i+side]
                tile = frame[np.ix_(np.clip(y+np.arange(-50,51),0,719),
                                    np.clip(x+np.arange(-50,51),0,1279))]
                cv2.circle(tile,(50,50),5,(0,255,255),1)
                tiles.append(tile)
            crop = np.hstack(tiles)
            cv2.putText(crop,f'{key} #{n+1}',(3,16),0,.45,(0,255,255),1)
            crops.append(crop)
        pairs = p.match(a,b)
        src_xy,dst_xy = pairs[:,:2],pairs[:,2:]
        for normalized in (False,True):
            rng = np.random.default_rng(42+i)
            best_count = 0
            for step in range(2000):
                ids = rng.choice(len(pairs),4,replace=False)
                try:
                    H = p.dlt(src_xy[ids],dst_xy[ids],normalized)
                except (ValueError,np.linalg.LinAlgError):
                    continue
                mask = np.linalg.norm(p.project(H,src_xy)-dst_xy,axis=1)<=3
                if mask.sum()>best_count:
                    best_count = mask.sum()
                    best, inliers, iteration = H,mask,step+1
            if best_count<4:
                raise ValueError('No consensus')
            refit = p.dlt(src_xy[inliers],dst_xy[inliers],normalized)
            for method,H in [('four',best),('refit',refit)]:
                projected = p.project(H,checks[:,:2])
                errors = np.linalg.norm(projected-checks[:,2:],axis=1)
                tag = f'{key}_{method}_{int(normalized)}'
                np.savetxt(out/(tag+'.csv'),H,delimiter=',')
                rows.append(dict(pair=key,method=method,normalized=int(normalized),
                                 consensus=best_count,iteration=iteration,mean_px=errors.mean()))
                view = images[i+1].copy()
                for n,(xy,uv,error) in enumerate(zip(checks[:,2:],projected,errors),1):
                    details.append(dict(model=tag,point=n,u=uv[0],v=uv[1],error_px=error))
                    point = tuple(np.rint(xy).astype(int))
                    pred = tuple(np.rint(uv).astype(int))
                    cv2.line(view,point,pred,(0,255,255),2)
                    cv2.circle(view,point,6,(0,255,0),2)
                    cv2.drawMarker(view,pred,(0,0,255),cv2.MARKER_CROSS,12,2)
                    cv2.putText(view,str(n),(point[0]+8,point[1]-7),0,.6,(0,255,255),2)
                p.save(out/(tag+'.jpg'),view)
    p.save(out/'manual.jpg',np.hstack([np.vstack(crops[j:j+5]) for j in (0,5,10)]))
    table('points',details)
    table('results',rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    for task in ('e1a','e1b','e2','e3','e4','e5','e6','e7','e8','e9'):
        group.add_argument('--'+task,action='store_const',const=task,dest='task')
    task = parser.parse_args().task
    out = (root/'planar_results'/task if task in ('e5','e6','e8','e9') else base/task)
    out.mkdir(parents=True,exist_ok=True)
    images = [read(src/f'frame_{i:03}.jpg') for i in range(4)]
    if task in ('e1a','e1b'):
        e1(task=='e1a')
    else:
        globals()[task]()


