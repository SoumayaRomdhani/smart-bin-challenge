# Sprint 5 validation evaluation

EXP-401 epoch 7 classified 83/100 validation images correctly. Macro F1 was 0.829836. The original EfficientNet tied on accuracy with macro F1 of 0.828715. The one-epoch partial run scored 81% and 0.812225 macro F1.

The most frequent directed error was metal classified as glass (4 images). The lowest class F1 was metal (0.7368). The matrix rows are actual classes and columns are predictions.

The error gallery takes the first manifest example from each of the six most frequent distinct error directions. Grad-CAM shows the first two gallery errors and one correct prediction. Yellow indicates the greatest positive contribution on each individually normalized map. These coarse maps describe model sensitivity and cannot establish the cause of an error.

The fixed seed-42 validation split contains 20 images per class. One image changes overall accuracy by one percentage point and its class recall by five. Checkpoint selection and scoring used the same split. The small F1 advantage does not establish a generalization improvement. No independent test or repeated-seed estimate was obtained. Balanced validation support may differ from deployment class frequencies.

experiments.csv preserves historical benchmark fields. Blank entries indicate unmeasured quantities. The MobileNet baseline and its benchmark entry describe the same result. EXP-401 history contains an interrupted run, and only its saved best checkpoint was evaluated.

Checkpoint SHA-256: d6841da26d79da07d409ce6a54935ce008d4a9e06f3321f09cfd895cf13e7af8
