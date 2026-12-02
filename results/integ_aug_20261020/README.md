# 조건 6 (통합 + 증강) — 2026-10-20

## 왜

조건 4(A 전부 + B 5장)와 조건 5(B 5장 + 증강)는 **A 추가 여부와 증강 여부가 함께 달라서**, 원고의 "증강이 통합보다 평균 5.4 높다"는
두 요소를 가를 수 없었다. 조건 6을 더해 A 추가 × 증강 2×2 를 채운다 (임대윤 결정, 2026-10-20. KSC 마감 1주 연장 뒤).

|  | 증강 없음 | 증강 |
|---|---|---|
| B 5장 | 조건 1 | 조건 5 |
| A 전부 + B 5장 | 조건 4 | **조건 6** |

결과를 본 뒤 추가한 조건이다. 판정 점수 · 회차 · 학습 설정은 기존 조건과 같게 하고, 원고에도 나중에 추가했다고 밝힌다.

## 정의

- 학습 사진: 조건 4 와 같다 (A 전부 + B 학습 5장, 사진 이름 `<단위>__<파일>`)
- 증강: 조건 5 와 같다 (`configs/augment.json`). **A · B 사진 전부에 건다** (임대윤 결정: B 에만 걸지 않는다)
- 평가 사진 · 시드 · 갱신 횟수 등 나머지는 전부 조건 4 와 같다

## 묶음 (54개 = 15쌍 × 회차 1~3 + 비교 가능한 3쌍의 회차 4~6)

조건 4 가 분석에 실제로 쓰인 폴더와 똑같은 분할에서 만들었다. 재분할한 (쌍, 회차)는 재분할 쪽에서 먼저 만들고,
나머지는 이미 있는 묶음을 건너뛰게 해서 원래 분할로 만들었다.

    python3 src/prep_runs.py --conds c6 --root results/integ_aug_20261020 --pairs pairs_resplit_20261015.csv --splits splits_resplit20261015 --rounds 1,2,3,4,5,6
    python3 src/prep_runs.py --conds c6 --root results/integ_aug_20261020 --pairs pairs_resplit_20261015b.csv --splits splits_resplit20261015b --rounds 2
    python3 src/prep_runs.py --conds c6 --root results/integ_aug_20261020
    python3 src/prep_runs.py --conds c6 --root results/integ_aug_20261020 --pairs pairs_reverse.csv --splits splits_reverse

**대조 (2026-10-20):** 54개 묶음 모두 짝이 되는 조건 4 묶음(`resplit_20261015` 19개 · `union_aug_20261015` 35개)과
`train.json` · `val.json` 이 바이트 단위로 같고, 사진 링크도 같고, `manifest.json` 은 `condition` 과 `augment` 만 다르다.

## 돌리는 명령 (**GPU 승인과 `GPU점유.md` 기록 뒤에**)

    python3 src/driver.py --gpus <GPU> --root results/integ_aug_20261020 --conds c6 --by-round

모델 6개면 324번.

**실제 실행 (2026-10-20, GPU 0~3번, 임대윤 승인)**
- 시험: `--only Wood-impurities__R1` (6번) → `driver_smoke.out`
- 본 실행: `start_main_after_smoke.sh` 가 시험이 끝나기를 기다렸다가 확인(failed 없음 · passed 는 모두 augment=true)하고 위 명령을 띄운다.
  기록은 `watcher.log`, 진행은 `driver_main.out`. 처음 띄운 감시 스크립트는 프로세스 찾는 글자가 자기를 띄운 셸과도 맞아
  영영 기다리는 상태가 되어 종료했다(01:1x, 승인 받음). 고친 판이 두 번째로 띄운 것이다

## 결과표에 넣는 법

`build_table.py` 의 `--override` 를 2026-10-20 에 (쌍, 회차, 조건) 단위로 좁혔다 (2026-10-16 결과표는 그대로 나오는 것을 대조함).

    /opt/anaconda3/bin/python scripts/analysis/build_table.py <출력.csv> results/main_1333_20261007 results/main_1333_reverse_20261007 \
        results/extra_rounds_20261012 results/union_aug_20261015 results/integ_aug_20261020 --override results/resplit_20261015
