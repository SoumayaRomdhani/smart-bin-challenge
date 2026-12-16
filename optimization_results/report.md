# Sprint 8 validation comparison

Keep EXP-401. Five configurations scored 83/100. The original EfficientNet B0 plus ResNet18 with horizontal-flip TTA led on macro F1 (0.830605 versus 0.829836 for EXP-401). It fixed four baseline errors and introduced four, at about 4.1 times the measured forward cost.

The course README, sections 6 and Rules, explicitly suggests averaging predictions of the same image. It permits experiments starting with the listed ImageNet models and requires reproducible predictions and train-only training data. This supports horizontal-flip TTA directly. Combining permitted checkpoints is consistent with that wording, although the rules do not explicitly address cross-model ensembles. The README matched the initial repository commit d22d311. The live competition site could not be independently checked.

## Reading the results

In ranking.csv, E is EXP-401, B is original EfficientNet B0, M is MobileNetV3 Small and R is ResNet18. Coefficients give relative probability weights. The 13 predefined recipes were four singles, six equal pairs, the equal four-way vote, 2E+R and 3E+B+M+R. Each ran with an identity view alone and with identity and horizontal reflection equally weighted. A reflection preserves material identity. All voting uses softmax probabilities. Sorting uses accuracy, then macro F1, then inference time.

The highest-ranked ensemble recognized 16/20 metal images versus 14/20 for EXP-401. Glass and plastic each dropped from 17/20 to 16/20. Metal mistaken for glass fell from four to three, and plastic mistaken for glass rose from two to three. The equal four-way vote produced the largest metal recall among the tied leaders (17/20), but called five plastic images glass and achieved 14/20 plastic recall.

Timing measures a single warmed CPU pass per checkpoint and view, using four threads and batches of eight on preprocessed validation tensors. Ensemble costs sum the measured passes, including the flip operation where used. Decode, resize, model loading, final voting and app overhead are excluded. CPU load can affect the estimates.

The 100-image fixed split has 20 examples per class and has already guided checkpoint selection. Each image changes accuracy by one percentage point and class recall by five. Ranking 26 correlated recipes on the same split introduces selection optimism. The small F1 differences and accuracy ties provide no measured accuracy improvement. The hidden ranking remains uncertain.

## Reproduction in PowerShell

```powershell
Set-Location 'C:\Users\souma\smart-bin-challenge'
.\.venv\Scripts\python.exe -B .\optimization_results\evaluate.py
```

The evaluator reuses eight probability arrays across four cache files. Cache keys cover transformed validation inputs, manifest, checkpoint hashes, code and environment metadata. For fresh timings, copy evaluate.py to a new empty directory and run that copy from the same repository working directory. It writes all results beside itself.
