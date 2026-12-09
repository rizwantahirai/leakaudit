# Changelog

## v0.2.0

**Fixed — class-stratified split now follows the paper's procedure.**
`leak_free_split(..., label=...)` now splits in two grouped, class-stratified stages with
`StratifiedGroupKFold`: one of `round(1/test)` folds becomes the test set, then one of
`round((1-test)/val)` folds of the remainder becomes the validation set. With
`ratios=(0.70, 0.15, 0.15)` this gives about 71/14/14 (7 folds, then 6) and reproduces the
split files used in the paper exactly (HAM10000 and PAD-UFES-20: 100% of images assigned
identically).

In v0.1.0, the stratified branch used `round(1/0.3) = 3` folds for the held-out part
(about 67/16.5/16.5) and divided validation and test without stratification. Splits from
v0.1.0 were still group-disjoint (no leakage), but they did not match the paper.

**Added** — tests that check the two-stage, stratified procedure and that it reproduces the
paper's split procedure.

## v0.1.0

First release: leakage audit (duplication rate, leakage rate, groups spanning partitions),
group-disjoint splitting, and `assert_no_leakage`. Superseded by v0.2.0 for reproducing the
paper's splits.
