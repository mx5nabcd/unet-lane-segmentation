# U-Net 기반 차선 검출

자동차 주행 이미지에 U-Net을 적용해 차선을 검출했습니다. TensorFlow와 Keras로 모델을 학습한 뒤, OpenCV로 예측 결과를 주행 영상에 겹쳐 실제 차선과 비교했습니다.

![고속도로 주행 영상에 U-Net을 적용한 결과](assets/dashcam-lanes.jpg)

위 주행 장면에서 네 개의 차선을 모두 검출했습니다.

## 데이터 전처리와 모델 학습

차선 좌표를 모델 학습에 사용할 수 있도록 이진 마스크로 변환했습니다. 각 좌표에 원을 그려 차선과 배경을 구분한 뒤, 도로 이미지와 정답 마스크를 각각 256×256픽셀로 줄여 학습에 사용했습니다.

![도로 이미지와 U-Net의 예측 결과, 정답 마스크 비교](assets/lane-example.png)

*왼쪽부터 입력 이미지, 모델 예측, 정답 마스크*

## 마스크 두께에 따른 학습 결과

같은 차선 좌표에 반지름 10픽셀과 17픽셀의 원을 그려 두께가 다른 두 종류의 마스크를 만들었습니다. 각 마스크로 U-Net을 학습시킨 뒤 검증 손실을 비교했습니다.

| 원의 반지름 | 최저 검증 손실 | 해당 에포크 |
| --- | ---: | ---: |
| 17px | 약 0.20 | 12 |
| 10px | 약 0.30 | 13 |

![반지름 17픽셀과 10픽셀 조건에서의 학습 손실 및 검증 손실 비교](assets/radius-loss.png)

반지름을 17픽셀로 설정했을 때 검증 손실이 더 낮았습니다. 해당 모델의 테스트 손실은 0.2906이었으며, 실제 주행 영상에서도 이 모델로 차선을 검출했습니다.

마스크가 두꺼워지면 정답 영역도 넓어지므로, 검증 손실의 차이만으로는 실제 차선 위치를 얼마나 더 정확하게 예측했는지 판단하기 어렵습니다.

## 실행 방법

Windows PowerShell과 Python 3.12 환경에서 실행을 확인했습니다. 저장소에 학습된 가중치가 없으므로 영상 분석 전에 모델 학습을 먼저 진행해 주세요.

| 입력 파일 | 경로 및 형식 |
| --- | --- |
| 학습 이미지 | `data/raw/` 아래에 라벨 파일의 상대 경로와 일치하도록 배치 |
| 라벨 파일 | `data/raw/label_data_0313.json` · 이미지 경로(`raw_file`), 차선별 가로 좌표(`lanes`), 세로 좌표(`h_samples`)를 한 줄에 한 이미지씩 기록한 JSON Lines 파일 |
| 블랙박스 영상 | `data/drive.mp4` |

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# 학습 이미지와 정답 마스크 생성
python prepare_data.py --dataset-root data/raw --labels data/raw/label_data_0313.json --output-dir data/prepared-r17 --radius 17

# 검증 손실이 가장 낮은 모델 저장
python train.py --data-dir data/prepared-r17 --model-out artifacts/lane.keras

# 블랙박스 영상에서 차선 검출
python predict_video.py --model artifacts/lane.keras --input data/drive.mp4 --output artifacts/drive-lanes.mp4
```

[실험 노트북](lane_detection.ipynb)에서는 전처리부터 모델 학습까지 순서대로 실행하고, 검증 이미지의 예측 결과를 정답 마스크와 비교할 수 있습니다. 위와 같은 폴더 구조라면 첫 번째 코드 셀에서 `dataset_root = Path("data/raw")`로 설정해 주세요.
