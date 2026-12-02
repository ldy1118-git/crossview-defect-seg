# 세 쌍 분할 다시 만들기 — 2026-10-15

## 왜

장준원 확인(`docs/검증요청_장준원_2026-10-15.md` B-1)에서 **같은 장면을 플래시 · 밝기 · 해상도만 바꿔 찍은 사진 묶음**이 나왔다.
분할과 대조하니 아래 세 쌍에서 그런 묶음이 회차마다 학습 5장과 평가 사진으로 갈려 있었다.
새 구도 사진으로 학습하는 조건(1 · 3 · 4 · 5)의 점수가 부풀 수 있다. 세 쌍 모두 "비교 가능한 6쌍"에 든다.

| 쌍 | 목표 단위 | 예전 분할에서 갈린 묶음 (회차 1~6) |
|---|---|---|
| Cable-break_C-A · Cable-break_D-A | Cable-break-A | 2 · 2 · 2 · 2 · 0 · 1 |
| Cable-thunderbolt_rev | Cable-thunderbolt-B | 1 · 1 · 1 · 1 · 1 · 0 |

## 무엇을 했나 (임대윤 결정: 사진은 빼지 않고, 같은 장면 묶음을 학습 · 평가 한쪽에만 둔다)

- 묶음: `configs/keep_together_20261015.csv` — 장준원 목록과 논문 ① 중복 목록(`configs/excluded_images.csv`)을 이어 붙이고(한쪽에서 A=B, 다른 쪽에서 B=C 면 한 묶음), 이미 뺀 사진은 제외
- 분할: `03_data/pose_transfer/splits_resplit20261015/` (회차 1~6). 만든 명령
  `make_splits.py --pairs pairs_resplit_20261015.csv --tag resplit20261015 --keep keep_together_20261015.csv --first-round 1 --last-round 6`
  예전에 갈린 묶음이 없던 회차(Cable-break R5 · thunderbolt R6)는 분할이 예전과 같다
- 묶음: 3쌍 × 6회차 × 6조건(c1 · c2a · c2b · c3 · c4 · c5) = 108, 모델 6개면 648번
- 예전 결과(`main_1333_reverse_20261007` 의 회차 1~3, `extra_rounds_20261012` 의 회차 4~6, `union_aug_20261015` 의 이 세 쌍)는 **지우지 않는다.** 분석에서 이 세 쌍은 이 폴더의 결과로 바꾼다

## 같이 확인된 것

- Electronics-damage-A 의 `000014` · `000029` 도 같은 장면이다. 정방향 Electronics 쌍(목표 Electronics-damage-A)의 회차 1~3 분할에서는 갈리지 않아 다시 만들지 않았다
- Cable-thunderbolt-A 의 같은 장면 묶음은 모두 이미 빠져 있었다 (논문 ① 중복 목록)

## 덧붙임 — Cable-break_A-C 회차 2 (2026-10-15 저녁)

장준원이 Cable-break-C 의 `000069` · `000100` · `000136` 을 "결함이 비슷해 재확인 필요"로 남겼다. 판정 전이지만 같은 쪽에 두는 것은 손해가 없어
보수적으로 묶었다 (`keep_together_20261015.csv` 마지막 줄, `pairs_resplit_20261015b.csv`, 분할 `splits_resplit20261015b/`).
회차 1 · 3 은 분할이 예전과 같아 다시 돌리지 않고, **회차 2 만** 6조건 묶음을 이 폴더에 넣었다 (36번).
분석에서 Cable-break_A-C 회차 2 는 이 폴더의 결과로 바꾼다. 이 쌍은 조건 1 평균이 2.8 로 0점 근처인 쌍이다.
