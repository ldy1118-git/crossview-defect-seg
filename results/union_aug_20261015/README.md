# 조건 4 (통합) · 조건 5 (증강) — 2026-10-15

교수님 지시 "증강도 추가해서 실험하고, 구도가 다른 데이터셋을 통합했을 때의 영향으로 논문 작성하기" 에 따른 실험.
정의는 `../../docs/실험개요_2026-10-07.md` 3절.

- `data/<쌍>__R<회차>__c4` : 학습 = A 전부 + B 학습 5장 (사진 이름은 `<단위>__<파일>`)
- `data/<쌍>__R<회차>__c5` : 학습 = B 학습 5장, manifest 의 `"augment": true` → 증강 (`configs/augment.json`)
- 평가 사진은 같은 쌍 · 회차의 기존 묶음(`main_1333_20261007` · `main_1333_reverse_20261007`)과 같다 (만들 때 90개 모두 대조함)
- 정방향 8쌍 + 반대 7쌍 × 회차 1~3 × 2조건 = 90 묶음. 모델 6개면 540번

만든 명령

    python3 src/prep_runs.py --conds c4,c5 --root results/union_aug_20261015
    python3 src/prep_runs.py --conds c4,c5 --root results/union_aug_20261015 --pairs pairs_reverse.csv --splits splits_reverse

돌리는 명령 (**GPU 점유 승인과 GPU점유.md 기록 뒤에**)

    python3 src/driver.py --gpus <GPU> --root results/union_aug_20261015 --conds c4,c5

YOLO 는 `env/pilot_modern` 이 서버 재설치(2026-10-15)로 깨져 있다 (torch 없음). 다시 만들기 전에는 돌지 않는다.
