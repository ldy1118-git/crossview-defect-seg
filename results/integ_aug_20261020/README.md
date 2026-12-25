# 조건 6 (통합 + 증강), 2026-10-20

조건 번호는 코드 이름(`c1`~`c6`)을 따르며 논문의 실험 번호와는 다르다.
'반복'은 학습 이미지를 바꿔 가며 되풀이한 실험을 말하고, 코드와 결과표에는 '회차'(R1~R6)로 적혀 있다.

## 추가한 이유

조건 4(A 전체 + B 5장)와 조건 5(B 5장 + 증강)는 **A 추가 여부와 증강 여부가 함께 달라서**, 원고의 "증강이 통합보다 평균 5.4 높다"는
결과가 둘 중 무엇 때문인지 구분할 수 없었다. 조건 6을 추가해 A 추가와 증강의 효과를 2×2로 비교한다 (임대윤 결정, 2026-10-20. KSC 마감이 1주 연장된 뒤).

|  | 증강 없음 | 증강 |
|---|---|---|
| B 5장 | 조건 1 | 조건 5 |
| A 전체 + B 5장 | 조건 4 | **조건 6** |

결과를 본 뒤 추가한 조건이다. 평가 점수, 반복, 학습 설정은 기존 조건과 같게 하고, 원고에도 나중에 추가했다고 밝힌다.

## 정의

- 학습 이미지: 조건 4와 같다 (A 전체 + B 학습 5장, 이미지 이름은 `<단위>__<파일>`)
- 증강: 조건 5와 같다 (`configs/augment.json`). **A와 B 이미지 모두에 적용한다** (임대윤 결정: B에만 적용하지 않는다)
- 평가 이미지, seed, iteration 수 등 나머지는 모두 조건 4와 같다

## 실험 세트 (54개 = 15쌍 × 반복 1~3 + 재분할한 3쌍 × 반복 4~6)

조건 4의 분석에 실제로 쓴 폴더와 같은 분할을 사용했다. 재분할한 (쌍, 반복)은 재분할 설정으로 먼저 만들고,
나머지는 이미 있는 세트를 건너뛰게 해서 원래 분할로 만들었다.

    python3 src/prep_runs.py --conds c6 --root results/integ_aug_20261020 --pairs pairs_resplit_20261015.csv --splits splits_resplit20261015 --rounds 1,2,3,4,5,6
    python3 src/prep_runs.py --conds c6 --root results/integ_aug_20261020 --pairs pairs_resplit_20261015b.csv --splits splits_resplit20261015b --rounds 2
    python3 src/prep_runs.py --conds c6 --root results/integ_aug_20261020
    python3 src/prep_runs.py --conds c6 --root results/integ_aug_20261020 --pairs pairs_reverse.csv --splits splits_reverse

**확인 (2026-10-20):** 54개 세트 모두 대응하는 조건 4 세트(`resplit_20261015` 19개, `union_aug_20261015` 35개)와
`train.json`, `val.json`이 바이트 단위로 같고 이미지 링크도 같다. `manifest.json`은 `condition`과 `augment` 값만 다르다.

## 실행 명령 (**GPU 사용 승인을 받고 `GPU점유.md`에 기록한 뒤 실행**)

    python3 src/driver.py --gpus <GPU> --root results/integ_aug_20261020 --conds c6 --by-round

모델 6개를 모두 실행하면 324회이다.

**실제 실행 (2026-10-20, GPU 0~3번, 임대윤 승인)**
- 시험 실행: `--only Wood-impurities__R1` (6회), 기록은 `driver_smoke.out`
- 본 실행: `start_main_after_smoke.sh`가 시험 실행이 끝나기를 기다렸다가 결과를 확인하고(failed 없음, passed는 모두 augment=true) 위 명령을 실행한다.
  기록은 `watcher.log`, 진행 상황은 `driver_main.out`에 남는다. 처음 실행한 감시 스크립트는 프로세스를 찾는 검색어가 자신을 실행한 셸에도 걸려
  끝없이 기다리는 상태가 되어 종료했다(01:1x, 승인받음). 지금 스크립트는 이 문제를 고쳐 다시 실행한 것이다

## 결과표에 넣는 방법

`build_table.py`의 `--override`가 결과를 바꾸는 단위를 2026-10-20에 (쌍, 반복, 조건)으로 좁혔다. 2026-10-16 결과표가 이전과 똑같이 나오는 것도 확인했다.

    /opt/anaconda3/bin/python scripts/analysis/build_table.py <출력.csv> results/main_1333_20261007 results/main_1333_reverse_20261007 \
        results/extra_rounds_20261012 results/union_aug_20261015 results/integ_aug_20261020 --override results/resplit_20261015
