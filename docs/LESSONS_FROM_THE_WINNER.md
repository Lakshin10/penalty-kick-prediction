# What I learned from the top solution

Ahmed Jaheen (team Watermelon Juice) was 1st of 44 teams on the public leaderboard with 0.88555 when he presented. Our best public score was 0.77611. This is my own summary of his class presentation, compared with what we did. All credit for that method is his.

## Where the gap came from

| | Top solution | Ours |
|---|---|---|
| Video model | Frozen V-JEPA 2 ViT-g, read at body keypoints | Frozen V-JEPA 2 ViT-L, pooled over the crop or read by a trained predictor |
| Kick accuracy of that model alone | 0.7215 | About 0.50 |
| Combining models | 59 models, calibrated and stacked | Equal average of 4 |
| Training data | About 2,000 extra clips from YouTube and SoccerNet | Competition clips only |
| Middle kicks | A dedicated rule at the end | A separate classifier, tried and rejected (-0.0004) |

## Three ideas I would use next time

**1. Where you read a model matters more than which model you use.** We tried V-JEPA 2 and dropped it because it was close to chance on the kick. He used the same family of frozen model, but sampled its features at the ankles, hips and other body points, from a crop centred on the lower body. That became his best single model. We already had the keypoints and never joined the two.

**2. Look at the errors one class at a time.** Middle kicks are 13.9% of the labels, and one of his late versions found only 7 of 181. A simple threshold rule for "middle" came with his last jump, from 0.85000 to 0.88555. We tried a separate middle-kick classifier, saw no gain and stopped there.

**3. Test again on fresh seeds.** Every gain he measured on the seeds used to pick an idea shrank by 0.23 to 0.68 points on new seeds. Sixteen later ideas failed that test. Our own rule (at least +0.003 and positive on every seed) had the same aim, but we checked on the seeds we had already looked at.

The last two steps, extra clips and the middle rule, were not measured separately, so it is not clear how much each one added.

## Where we agreed

Finding and tracking the right players comes first. Repaired tracks helped him too, and rebuilding ours was our largest gain.
