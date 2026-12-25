# 조건 4 (통합)와 조건 5 (증강), 2026-10-15

조건 번호는 코드 이름(`c1`~`c6`)을 따르며 논문의 실험 번호와는 다르다.
'반복'은 학습 이미지를 바꿔 가며 되풀이한 실험을 말하고, 코드와 결과표에는 '회차'(R1~R6)로 적혀 있다.

교수님 지시 "증강도 추가해서 실험하고, 구도가 다른 데이터셋을 통합했을 때의 영향으로 논문 작성하기"에 따른 실험이다.
정의는 `../../docs/실험개요_2026-10-07.md` 3절에 있다.

- `data/<쌍>__R<반복>__c4`: 학습 = A 전체 + B 학습 5장 (이미지 이름은 `<단위>__<파일>`)
- `data/<쌍>__R<반복>__c5`: 학습 = B 학습 5장. manifest의 `"augment": true`로 증강을 적용한다 (`configs/augment.json`)
- 평가 이미지는 같은 쌍, 같은 반복의 기존 실험 세트(`main_1333_20261007`, `main_1333_reverse_20261007`)와 같다 (만들 때 90개 모두 확인함)
- (정방향 8쌍 + 역방향 7쌍) × 반복 1~3 × 조건 2개 = 90개 세트. 모델 6개를 모두 실행하면 540회이다

만든 명령

    python3 src/prep_runs.py --conds c4,c5 --root results/union_aug_20261015
    python3 src/prep_runs.py --conds c4,c5 --root results/union_aug_20261015 --pairs pairs_reverse.csv --splits splits_reverse

실행 명령 (**GPU 사용 승인을 받고 `GPU점유.md`에 기록한 뒤 실행**)

    python3 src/driver.py --gpus <GPU> --root results/union_aug_20261015 --conds c4,c5

YOLO 실행 환경인 `env/pilot_modern`은 서버 재설치(2026-10-15)로 torch가 없어져 쓸 수 없다. 환경을 다시 만든 뒤에 실행해야 한다.
