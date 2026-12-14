# Computer Vision Term Project

12223536 김동환

![Set 1 최종 파노라마](planar_results/harris/panorama.png)

Set 1은 제자리에서 회전하며 찍은 네 Frame을 두 번째 Frame 기준으로 합성했다. Set 2는 측면 이동 시 가까운 간판과 먼 배경의 이동량 차이를 비교했다.

## 실행 환경

Windows에서 Python 3.12.9, NumPy 2.2.4, opencv-python 5.1.0.95로 실행했다. 저장소 최상위 폴더에서 다음 명령을 실행한다.

~~~powershell
python -m pip install -r requirements.txt
python panorama.py --harris
~~~

결과는 [Harris 결과 폴더](planar_results/harris)에 저장한다. SIFT Detector로 합성하려면 `python panorama.py --sift`를 실행한다. 기존 통계와 그림은 재실행 시 갱신된다.

## 입력 자료

|구분|원본 영상|추출 결과|수동 대응점|
|---|---|---|---|
|Set 1|[Visionterm_Set1.MOV](Visionterm_Set1.MOV)|[4장 및 추출 로그](globalpark_set1_3495)|[세 쌍에 각 5점](checkpoints.json)|
|Set 2|[Visionterm_Set2.MOV](Visionterm_Set2.MOV)|[2장 및 추출 로그](globalpark_set2_3496)|[한 쌍에 5점](checkpoints_set2.json)|

원본은 3840×2160, 30 fps이며 추출 Frame은 1280×720이다. 제공된 extract_frames.py로 추출한 summary.json의 IMG_3495.MOV와 IMG_3496.MOV는 각각 Set 1과 Set 2의 변경 전 파일명이다. E7은 Set 1 원본을 직접 읽는다. 다른 실험은 저장된 Frame을 사용한다.

## 실험 재현

|실험|실행 명령|결과|
|---|---|---|
|E1a Detector 비교|`python experiments.py --e1a`|[통계](experiments/e1a/results.csv)|
|E1b Descriptor 개선 및 제거|`python experiments.py --e1b`|[통계](experiments/e1b/results.csv)|
|E2 Ratio Test|`python experiments.py --e2`|[통계](experiments/e2/results.csv)|
|E3 DLT 정규화와 재추정|`python experiments.py --e3`|[통계](experiments/e3/results.csv)|
|E4 RANSAC 반복 수와 임계값|`python experiments.py --e4`|[통계](experiments/e4/results.csv)|
|E5 Warping과 Hole|`python experiments.py --e5`|[통계](planar_results/e5/results.csv)|
|E6 Blending 폭|`python experiments.py --e6`|[통계](planar_results/e6/results.csv)|
|E7 Frame 간격|`python experiments.py --e7`|[통계](experiments/e7/results.csv)|
|E8 기준 Frame|`python experiments.py --e8`|[통계](planar_results/e8/results.csv)|
|E9 Set 2 시차|`python experiments.py --e9`|[통계](planar_results/e9/results.csv)|

- E3의 [점별 오차](experiments/e3/points.csv)와 E4의 [270회 실행 기록](experiments/e4/runs.csv), E7의 [인접 쌍별 통계](experiments/e7/pairs.csv)를 함께 제공한다.
- E8에서 첫 Frame 기준은 투영 분모가 0을 지나므로 캔버스 크기를 unbounded로 표기했다.
- E9는 39개 매칭 중 6개만 합의해 재추정 기준 8개에 미달했다. 채택하지 않은 RANSAC 후보에 대한 [점별 오차](planar_results/e9/checkpoints.csv)의 평균은 355.93px이다. 수동점 1–3은 간판, 4–5는 배경이다. 후보를 평가한 뒤 합성을 중단하므로 Set 2 파노라마는 생성되지 않는다.
- 보고서의 임계값 비교는 `python compare_threshold.py`와 `python compare_sift_threshold.py`로 실행한다. [Harris](threshold_comparison)와 [SIFT](sift_threshold_comparison)의 각 stats.json에서 detected의 평균, inliers의 합, manual_px의 평균을 확인할 수 있다. 이 비교에서는 최대 5회, E3에서는 1회 재추정한다.

## 코드 구성

detection.py는 Harris와 SIFT Detector를, panorama.py는 Descriptor부터 Blending까지를 구현한다. experiments.py는 실험 조건과 평가를 관리한다. extract_frames.py와 test_pairs.py는 수업 제공 파일이다. E1b 개선은 [Lowe (2004)](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf)를 참고했다.

README 파일 작성은 AI의 도움을 받아서 진행했다.
