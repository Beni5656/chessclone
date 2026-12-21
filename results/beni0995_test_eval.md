# Evaluation: beni0995

Split `test`: 244 games, 7526 moves (2026-10-17 to 2026-12-20). Metric: move-match accuracy (model's top move == move actually played).

## Overall

|     |   moves | generic_rapid+400   | personal_full   |
|:----|--------:|:--------------------|:----------------|
| all |    7526 | 51.0%               | 53.9%           |

## By game phase

| phase      |   moves | generic_rapid+400   | personal_full   |
|:-----------|--------:|:--------------------|:----------------|
| opening    |    2382 | 42.3%               | 52.2%           |
| middlegame |    3105 | 54.0%               | 54.0%           |
| endgame    |    2039 | 56.4%               | 55.8%           |

## By clock before the move

| clock   |   moves | generic_rapid+400   | personal_full   |
|:--------|--------:|:--------------------|:----------------|
| <10s    |     482 | 50.6%               | 51.2%           |
| 10-30s  |    1232 | 55.1%               | 54.7%           |
| 30-60s  |    1458 | 49.9%               | 52.3%           |
| 1-3min  |    2148 | 53.5%               | 54.9%           |
| >3min   |    2206 | 47.0%               | 54.1%           |

## By time class

| time_class   |   moves | generic_rapid+400   | personal_full   |
|:-------------|--------:|:--------------------|:----------------|
| blitz        |    3937 | 53.0%               | 55.8%           |
| bullet       |    1880 | 45.6%               | 48.3%           |
| rapid        |    1709 | 52.3%               | 55.7%           |
