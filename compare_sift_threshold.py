"""Compare three SIFT contrast thresholds on the four extracted Set 1 frames."""
import json
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np
import detection
import panorama as p
import test_pairs

root = Path(__file__).resolve().parent
out = root/'sift_threshold_comparison'
out.mkdir(exist_ok=True)
images = [cv2.imdecode(np.fromfile(root/'globalpark_set1_3495'/f'frame_{i:03}.jpg',np.uint8),1) for i in range(4)]
grays = [cv2.cvtColor(img,cv2.COLOR_BGR2GRAY).astype(np.float32)/255 for img in images]
manual = json.loads((root/'checkpoints.json').read_text(encoding='utf-8-sig'))
views = []
for threshold in (0.012,0.01333,0.03):
    start = perf_counter()
    points = [detection.sift(g,threshold) for g in grays]
    features = [p.describe(g,pts) for g,pts in zip(grays,points)]
    stats = dict(threshold=threshold,detected=list(map(len,points)),pairs=[],synthetic=[])
    models = []
    for i in range(3):
        pairs = p.match(features[i],features[i+1])
        H,mask,err = p.ransac(pairs,42+i)
        models.append(H)
        checks = np.asarray(manual[f'{i}-{i+1}'])
        errors = np.linalg.norm(p.project(H,checks[:,:2])-checks[:,2:],axis=1)
        stats['pairs'].append(dict(matches=len(mask),inliers=int(mask.sum()),manual_px=float(errors.mean())))
    stats['seconds_to_models'] = perf_counter()-start
    for factor in (1.5,2,3):
        small,T = test_pairs.downscaled_copy(grays[0],factor)
        target = p.describe(small,detection.sift(small,threshold))
        pairs = p.match(features[0],target)
        ids = np.arange(len(pairs))
        ok = test_pairs.correct_matches(pairs[:,:2],pairs[:,2:],np.column_stack((ids,ids)),T)
        stats['synthetic'].append([factor,len(ok),int(ok.sum())])
    folder = out/str(threshold)
    folder.mkdir(exist_ok=True)
    print(stats,flush=True)
    (folder/'stats.json').write_text(json.dumps(stats,indent=2))
    view = images[0].copy()
    for x,y in points[0][:,:2].astype(int):
        cv2.circle(view,(int(x),int(y)),2,(0,255,255),1)
    cv2.putText(view,f"{threshold}   n={len(points[0])}",(22,45),0,1,(0,0,0),2)
    views.append(view)
    transforms,shape = p.chain(models,1,images[0].shape)
    p.blend(images,transforms,shape,'bilinear',folder)
    result = cv2.imdecode(np.fromfile(folder/'panorama.png',np.uint8),1)
    p.save(folder/'final_small.jpg',result[::3,::3])
p.save(out/'detections.jpg',np.vstack(views))

