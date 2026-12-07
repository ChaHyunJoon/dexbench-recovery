# DexBench failure-recovery wrapper

기반 정책(GR00T 등)을 감싸서, 실패 신호가 보이면 복구 동작을 대신 내보내는 Manifold 정책 서버입니다.

```
Manifold 시뮬레이터 ──관측──▶ serve.py → RecoveryPolicy.predict
                                  ├─ 1. 관절값 기록
                                  ├─ 2. 복구 루틴 실행 중이면 다음 동작 반환
                                  ├─ 3. 실패 감지 → 복구 루틴 시작
                                  └─ 4. 정상이면 기반 정책 동작 반환
```

## 파일 구성

| 파일 | 역할 |
|---|---|
| `serve.py` | Manifold에 띄우는 진입점. 입출력 규격(`PolicySignature`) 정의 |
| `config.py` | 관절 배치, 카메라, chunk 크기, 감지·복구 임계값 |
| `recovery/policy.py` | 래퍼 본체 (`reset`, `predict`) |
| `recovery/base_policy.py` | 기반 정책: `HoldPose`(정지), `Gr00tPolicy`(GR00T N1.7을 수정 없이 프로세스 안에서 실행) |
| `recovery/adapter.py` | Manifold 관측 ⇄ GR00T 입력/출력 변환 (카메라 이름, 관절 순서, 언어 키, 32→16 스텝) |
| `recovery/layout.py` | 62개 관절 이름표. GR00T 관절 그룹을 이름으로 Manifold 순서에 매핑 |
| `recovery/detector.py` | 실패 감지: JAMMED(막힘), STUCK(멈춤), GRASP_CHANGE(손 관절 급변) |
| `recovery/routines.py` | 복구 동작: Settle, Retreat(이력 따라 후퇴), WristWiggle(손목 흔들기) |
| `recovery/library.py` | 실패 유형 → 복구 루틴 매핑 |
| `recovery/logger.py` | 감지·복구 이벤트를 `logs/events-*.jsonl`과 stdout(`RECOVERY_EVENT {json}`)에 기록 |
| `recovery/viewer.py` | `LIVE_VIEW=1`일 때 머리 카메라 실시간 창 |
| `tests/test_local.py` | GPU·Manifold 없이 돌리는 로컬 테스트 |
| `docs/dexbench-lite-0.1.6.spec.json` | `manifold benchmark spec`으로 받은 DexBench Lite 규격 |
| `docs/DESIGN.md` | 전체 설계, 위험 요소, 실행 계획과 예산 |
| `docker/Dockerfile` | Manifold용 정책 이미지 (GR00T + 가중치 + 래퍼) |
| `.github/workflows/build-image.yml` | GitHub에서 이미지 빌드·자체 점검·푸시 (`-base`, `-rec` 두 태그) |
| `tools/selfcheck.py` | 이미지 안에서 크레딧 쓰기 전 점검 |
| `tools/fetch_run.py`, `tools/compare_runs.py` | 실행 결과·이벤트 내려받기, 베이스라인 대비 비교 |

## 로컬 테스트 (비용 없음)

```powershell
cd D:\RECL_차현준\26-2\dexbench-recovery
.venv\Scripts\python.exe tests\test_local.py
```

## Manifold에서 실행 (크레딧 사용)

GR00T는 Manifold GPU 위의 컨테이너로 돌립니다. 로컬에는 WSL·Docker가 필요 없습니다.
자세한 단계와 예산은 `docs/DESIGN.md` 8절을 보세요.

1. GitHub 저장소에 올리고, `HF_TOKEN` 시크릿(nvidia/Cosmos-Reason2-2B 라이선스를 수락한 계정의 읽기 토큰)을 등록합니다.
2. Actions → `build-policy-image` → 버전(예: `0.1.0`)으로 실행합니다. 빌드, 자체 점검, `ghcr.io/<owner>/dexbench-recovery:<버전>-base` / `-rec` 푸시까지 합니다.
3. ghcr 패키지를 공개로 바꾸거나 Bifrost에 풀 권한을 요청합니다.
4. 등록합니다(무료):

```powershell
$m = "$env:APPDATA\Python\Python315\Scripts\manifold.exe"
& $m policy init recovery-wrapper --image ghcr.io/<owner>/dexbench-recovery:0.1.0-base --minimum-gpu-memory-gb 16
& $m policy init recovery-wrapper --image ghcr.io/<owner>/dexbench-recovery:0.1.0-rec  --minimum-gpu-memory-gb 16
```

5. 스모크 테스트: `-base`를 제출하고 에피소드 1~2개 뒤 `run cancel`, 결과를 확인합니다.
6. 전체 실행: `-base`, `-rec`을 각각 `dexbench-lite:0.1.6`에 제출합니다.
7. 비교:

```powershell
py -3.15 tools\fetch_run.py <베이스라인 run id>
py -3.15 tools\fetch_run.py <복구 run id>
.venv\Scripts\python.exe tools\compare_runs.py results\<베이스라인 id> results\<복구 id>
```

`HoldPose`로 파이프라인만 시험할 때는 예전처럼 로컬에서 띄울 수 있습니다:
`manifold policy serve recovery-wrapper:0.0.x -- .venv\Scripts\python.exe serve.py`

## 환경 변수

| 변수 | 값 | 의미 |
|---|---|---|
| `BASE_POLICY` | `hold`(기본) / `groot` | 기반 정책 |
| `RECOVERY` | `1`(기본) / `0` | `0`이면 기반 정책만 동작(베이스라인). 감지기는 섀도 모드로 기록만 함 |
| `EXECUTION_STEPS` | `16`(기본) | chunk 16개 중 실행할 동작 수. 두 실행에서 같아야 함 |
| `GROOT_MODEL_PATH` | 경로 | GR00T 체크포인트 (이미지 안 `/opt/models/groot`) |
| `GROOT_DEVICE` | `cuda:0` / `cpu` | GR00T 장치 |
| `GROOT_MISSING_CAMERA` | `black`(기본) / `copy:head_left` | DexBench가 주지 않는 카메라(손목)를 채우는 방법 |
| `LIVE_VIEW` | `0`(기본) / `1` | 머리 카메라 실시간 창 |
| `LOG_DIR` | 경로 | 이벤트 로그 위치 (기본 `logs/`) |

## 알려진 한계

`docs/DESIGN.md` 7절에 자세히 있습니다.

- **체크포인트와 카메라가 맞지 않습니다.** 공개된 DexBench GR00T 체크포인트(CSI-Dex)는 손목 카메라 2개로 학습됐지만 DexBench는 머리 카메라만 줍니다. 빠진 카메라는 검은 화면으로 채웁니다. RLWRLD의 머리 카메라 체크포인트를 받으면 Dockerfile의 `GROOT_CKPT_*` 두 값만 바꾸면 됩니다.
- **관절 순서는 문서로 확인했고 실측은 아직입니다.** RLWRLD 문서 기준으로 손 관절은 단계별로 왼손 5개, 오른손 5개가 번갈아 나옵니다(`recovery/layout.py`). 스모크 실행에서 기록되는 `q0`로 확인해야 합니다.
- **정책 컨테이너 GPU도 과금되는지 모릅니다.** 스모크 실행 후 `manifold billing transactions`로 확인합니다.
- **임계값은 추정치입니다.** 베이스라인의 섀도 감지 기록을 보고 조정해야 합니다.
- **Windows에서는 `winshim.py`가 필요합니다.** manifold-sdk가 Unix 전용 `resource` 모듈을 import하기 때문입니다. 리눅스 이미지에서는 아무 일도 하지 않습니다.
