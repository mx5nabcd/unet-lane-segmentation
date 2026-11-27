# U-Net 기반 도로 영상 차선 분할

학부 팀 프로젝트에서 차량의 전방 영상에 차선 위치를 표시했습니다. TuSimple의 차선 좌표를 픽셀 단위 마스크로 변환하고, U-Net이 예측한 영역을 원래 프레임 위에 겹쳤습니다.

![입력 도로 사진, U-Net 예측 마스크, 정답 마스크 순으로 비교한 그림](assets/lane-example.png)

왼쪽부터 입력 사진, 예측 마스크, 정답 마스크입니다. 예측은 세 차선의 방향을 따라가지만, 소실점 근처에서는 인접 차선이 붙고 오른쪽 차선은 정답보다 두껍게 나타납니다.

## 마스크 굵기에 따른 학습 결과

TuSimple의 차선 좌표에 원을 그려 정답 마스크를 만들었습니다. 같은 U-Net에 256×256 RGB 이미지를 입력하고, 원본 해상도에서 원의 반지름을 10픽셀과 17픽셀로 달리해 학습했습니다.

| 원의 반지름 | 검증 손실이 가장 낮았던 에포크 | 학습 손실 | 검증 손실 |
| ---: | ---: | ---: | ---: |
| 10픽셀 | 13 | 0.23 | 0.30 |
| 17픽셀 | 12 | 0.15 | 0.20 |

![반지름 17픽셀과 10픽셀에서 에포크에 따른 학습·검증 손실 변화](assets/radius-loss.png)

팀 실험에서 17픽셀 마스크의 검증 손실이 더 낮았고, 이 모델의 테스트 손실은 **0.2906**이었습니다. 표는 프로젝트 보고서의 반올림된 값을 옮겼습니다. 그래프의 옅은 선은 실제 로그이고, 진한 선은 평활화한 추세입니다.

## 블랙박스 영상에 적용한 결과

![반지름 17픽셀로 학습한 모델이 블랙박스 영상의 차선 위치를 빨간색으로 표시한 결과](assets/dashcam-lanes.jpg)

프로젝트에서 촬영한 블랙박스 영상에 17픽셀 모델을 적용했습니다. 이 장면에서는 네 차선 표시의 방향을 따라가지만, 가까운 곳에서도 예측이 점처럼 끊기고 먼 곳에서는 인접한 차선이 붙습니다.

## 실행 방법

Python 3.12 환경에서 다음 명령을 실행합니다. [TuSimple 학습 데이터](https://github.com/TuSimple/tusimple-benchmark/tree/master/doc/lane_detection)의 `clips/`와 라벨 파일을 `data/tusimple/`에 둡니다.

```shell
python -m pip install -r requirements.txt
python prepare_data.py --dataset-root data/tusimple --labels data/tusimple/label_data_0313.json --output-dir data/prepared-r17 --radius 17
python train.py --data-dir data/prepared-r17 --model-out artifacts/lane.keras
python predict_video.py --model artifacts/lane.keras --input data/drive.mp4 --output artifacts/drive-lanes.mp4
```

`--labels`에는 여러 라벨 파일을 지정할 수 있습니다. 학습 코드는 기본적으로 이미지의 20%를 검증용으로 분리하고, `1 - soft Dice` 손실이 가장 낮은 모델을 저장합니다. 위에 실린 그림은 팀 실험 당시의 예측이며, 새로운 영상에는 직접 학습한 가중치를 사용합니다. 출력 영상에서는 차선 확률이 0.5 이상인 픽셀을 화면 아래쪽에 빨간색으로 표시합니다.

[실험 노트북](lane_detection.ipynb)에서는 전처리와 학습을 단계별로 실행하고 검증 이미지의 예측을 정답 마스크와 비교할 수 있습니다.
