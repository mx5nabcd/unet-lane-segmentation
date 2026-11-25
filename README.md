# U-Net으로 블랙박스 영상에서 차선 찾기

고속도로 주행 사진에서 차선에 해당하는 픽셀을 찾아 영상 위에 겹쳐 표시하는 컴퓨터 비전 프로젝트입니다. 건양대학교 「AI 프로젝트 I」 팀 과제에서 진행한 실험을 바탕으로, TuSimple 라벨 전처리부터 U-Net 학습과 블랙박스 영상 추론까지 실행할 수 있도록 정리했습니다.

![고속도로 주행 사진, U-Net 예측 마스크, TuSimple 좌표에서 만든 정답 마스크를 왼쪽부터 비교한 그림](assets/lane-example.png)

수업 당시 노트북에 저장된 예시입니다. 가운데 예측은 세 차선의 방향을 따라가지만, 먼 곳에서는 서로 붙어 있고 오른쪽 차선은 정답보다 굵게 표시됩니다.

## 어떤 실험을 했나

TuSimple은 주행 구간마다 마지막 프레임의 차선을 좌표로 제공합니다. 팀은 각 좌표에 흰 원을 그려 한 장의 정답 마스크를 만들고, 원의 반지름이 학습에 미치는 영향을 비교했습니다. 입력은 256×256 RGB 이미지이고, 출력은 같은 크기의 차선 확률 지도입니다. U-Net은 해상도를 줄이며 추출한 특징과 원래 위치의 세부 정보를 결합합니다.

| 수업 실험 | 당시 기록 |
| --- | --- |
| 마스크 굵기 | 원본 해상도에서 반지름 10과 17픽셀을 비교했습니다. 중간보고서에는 반지름 17에서 검증 손실이 더 낮았고 테스트 손실은 0.2906이었다고 기록돼 있습니다. |
| 블랙박스 적용 | 프레임별 예측 위치를 빨간색으로 표시했습니다. 일부 장면에서는 최대 네 개 차선이 보였고, 점처럼 끊기는 구간도 있었습니다. |

## 실행하기

Python 3.12에서 아래 명령을 저장소 루트 기준으로 실행합니다. 예시는 Windows PowerShell용입니다.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Jupyter를 사용한다면 같은 환경에서 `python -m pip install jupyterlab`을 실행한 뒤 `python -m jupyterlab lane_detection.ipynb`를 열면 됩니다. 노트북에서 전처리, 학습, 검증 이미지 예측을 순서대로 확인할 수 있습니다. [실험 노트북](lane_detection.ipynb)

### 1. TuSimple 좌표를 정답 마스크로 변환

압축을 푼 **학습용** 데이터의 `clips/`와 라벨 파일을 아래처럼 둡니다. 각 라벨 파일은 한 줄에 한 프레임의 `raw_file`, `lanes`, `h_samples`가 기록된 JSON Lines 형식입니다. [TuSimple 공식 데이터 안내](https://github.com/TuSimple/tusimple-benchmark/tree/master/doc/lane_detection)

```text
data/tusimple/
├── clips/
│   └── .../20.jpg
└── label_data_0313.json
```

```shell
python prepare_data.py --dataset-root data/tusimple --labels data/tusimple/label_data_0313.json --output-dir data/prepared-r17 --radius 17
```

`--labels` 뒤에 여러 라벨 파일을 공백으로 이어 쓸 수 있습니다. 결과는 `images/`와 `masks/`에 같은 이름의 PNG 쌍으로 저장됩니다. 반지름을 비교하려면 `--radius 10`과 새 출력 경로 `data/prepared-r10`으로 한 번 더 실행합니다.

### 2. U-Net 학습

```shell
python train.py --data-dir data/prepared-r17 --model-out artifacts/lane.keras
```

기본값은 Adam 학습률 0.0005, 배치 크기 2, 최대 30에포크입니다. 이미지 쌍의 20%를 고정 시드 42로 검증용으로 분리합니다. 검증 손실이 가장 낮을 때의 모델을 저장하고, 4에포크 동안 개선이 없으면 학습을 종료합니다. 별도로 전처리한 검증 데이터가 있으면 `--val-dir`에 해당 폴더를 지정합니다.

### 3. 블랙박스 영상에 차선 표시

```shell
python predict_video.py --model artifacts/lane.keras --input data/drive.mp4 --output artifacts/drive-lanes.mp4
```

기본값은 차선 확률 0.5 이상인 픽셀을 빨간색으로 표시합니다. 원본 노트북처럼 화면 높이의 약 53% 지점부터 아래쪽을 표시하며, `--roi-start 0`으로 화면 전체를 볼 수 있습니다. `--threshold`로 임계값을 조정할 수 있습니다. 출력은 소리 없는 MP4 또는 AVI로, 입력의 프레임 크기와 재생 속도를 따릅니다.

**실행 검증** · Windows와 Python 3.12에서 합성 도로 이미지 4장으로 마스크 생성, 1에포크 학습, 체크포인트 재로딩, 검증 이미지 예측을 확인했습니다. 4프레임 영상을 MP4와 AVI로 각각 출력해 프레임 수, 해상도, 재생 속도와 차선 표시 영역도 확인했습니다.

## 원본 실험과 현재 코드

- **출처** · 수업에서 제공한 Hwan-ho Cho 교수의 「U-net application example: restoration」(2023)을 바탕으로, 팀이 도로 영상과 차선 마스크에 적용했습니다. 현재 코드도 수업의 4단계 U-Net 구조(필터 32 → 64 → 128 → 256 → 512)를 사용합니다.
- **손실 함수** · 보관된 노트북에서는 Dice 계수를 그대로 최소화했습니다. 현재 코드는 겹침이 클수록 손실이 작아지도록 `1 - soft_dice`를 사용하고, 학습 중 Dice 계수도 함께 출력합니다.
- **결과 해석** · 중간보고서의 실험 설정은 배치 32·최대 50에포크였고, 보관된 노트북에는 배치 2·최대 30에포크와 반지름 11인 전처리 셀이 남아 있습니다. 위 그림과 수치는 수업 당시 기록입니다. 당시 모델 가중치는 남아 있지 않아 이 버전으로 영상을 예측하려면 먼저 학습해야 합니다.
