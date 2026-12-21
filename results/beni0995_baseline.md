# Generic Maia-2 baseline: beni0995

Move-match accuracy of pretrained (not personalized) Maia-2 on 45,652 of my moves from
1,626 Chess.com games. Ratings are Chess.com ratings plus the offset shown, since
Maia-2 was trained on Lichess ratings.

| model        |   rating offset | all games   | train games only   |
|:-------------|----------------:|:------------|:-------------------|
| Maia-2 blitz |              +0 | 49.8%       | 49.72%             |
| Maia-2 blitz |            +200 | 50.5%       | 50.53%             |
| Maia-2 blitz |            +400 | 50.9%       | 51.00%             |
| Maia-2 rapid |              +0 | 49.9%       | 50.13%             |
| Maia-2 rapid |            +200 | 51.2%       | 51.49%             |
| Maia-2 rapid |            +400 | 51.7%       | 52.09%             |
| Maia-2 rapid |            +600 | 51.5%       | 52.08%             |
| Maia-2 rapid |            +800 | 51.2%       | 51.90%             |

The offset is chosen on **train games only** (so the test set plays no part in the choice):
**rapid model, +400** is used as the generic baseline and as the starting point for fine-tuning.
