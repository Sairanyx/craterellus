# Craterellus model comparison

**Claudia · Deep Learning final project**

## 1. Objective and scope

The project uses a custom CNN to screen photos for suppilovahvero (*Craterellus tubaeformis*) and a fine-tuned YOLO detector to locate individual mushrooms. This analysis uses the team's saved training histories, test results, annotations, and prediction examples to explain where each approach is useful and what the evidence supports. Eddie developed the CNN, Sasha trained and evaluated YOLO, Zoi contributed the verified annotations, and Benjamin handled preprocessing and storage. Eddie and Sasha shared responsibility for the split. [Team responsibilities](../docs/ARCHITECTURE.md)

To regenerate the derived CSVs and figures from the repository root with the existing environment, run:

```bash
uv run --no-sync python src/analysis/compare.py
```

The [analysis script](../src/analysis/compare.py) reads the tracked artifacts. The report identifies counts transcribed from images and cites the original evidence for qualitative observations.

## 2. Dataset and evaluation methodology

| Split | Photos | Positive | Negative | One instance | Multiple instances | Annotated boxes |
|---|---:|---:|---:|---:|---:|---:|
| Train | 283 | 249 | 34 | 65 | 184 | 1,071 |
| Validation | 57 | 50 | 7 | 15 | 35 | 225 |
| Test | 57 | 50 | 7 | 13 | 37 | 237 |

The 399 annotated photos include two indoor drone photos excluded from the modeling split. The modeling photos came from two phones during one forest visit. The split groups photos into approximately 3 m patches and assigns whole groups to one partition. The analysis verified that no patch ID appears in multiple splits. The test set contains nine patches, with 36 of 57 photos from one positive patch and all seven negatives from one other patch. These concentrations limit how much the held-out results tell us about a new forest, camera, or background. [Dataset documentation](../docs/dataset.md) · [Split methodology](../docs/split.md) · [Derived dataset table](../results/analysis/dataset_summary.csv) · [Instance counts](../results/analysis/dataset_instance_counts.csv) · [Patch counts](../results/analysis/dataset_patch_counts.csv)

An always-positive classifier scores **87.7% accuracy** on validation and test and has **50% balanced accuracy**. With 37 multi-instance photos among the 50 test positives, recognizing one mushroom can be sufficient for a correct photo label even when several other mushrooms are missed. Among the 237 test boxes, **212 (89.5%) cover under 1%** of their source image. Area is normalized width multiplied by normalized height. The 1% threshold is an analytical definition for this report. COCO size categories use different criteria. Small targets may lose detail when a whole photo is resized, and small box offsets can cause a large relative drop in overlap. [Tracked annotations](../dataset/labels) · [Label inventory](../dataset/label_status.csv)

![Photo composition by split and cumulative normalized bounding box area](../results/analysis/dataset_composition.png)

## 3. CNN optimization

| Run | Validation unit | Selected epoch / executed | Parameters | Val accuracy | Val balanced accuracy | Val ROC AUC |
|---|---|---:|---:|---:|---:|---:|
| 1 · baseline | Whole photo, 224 px | 30 / 30 | 2,600,385 | 87.7% | 50.0% | .826 |
| 2 · class weights | Whole photo, 224 px | 30 / 30 | 2,600,385 | 80.7% | 46.0% | .460 |
| 3 · larger input | Whole photo, 448 px | 30 / 30 | 11,316,673 | 12.3% | 50.0% | .500 |
| 3.1 · lower learning rate | Whole photo, 448 px | 30 / 30 | 11,316,673 | 87.7% | 50.0% | .870 |
| 4 · regularization | Whole photo, 448 px | 24 / 32 | 11,316,673 | 87.7% | 50.0% | .940 |
| 5 · crop inputs | Crop, 224 px | 17 / 25 | 2,600,385 | 95.1% | 93.8% | .989 |
| 6 · architecture and schedule | Crop, 224 px | 54 / 69 | 1,014,465 | 97.0% | 96.4% | .994 |

Epochs are one-based. Runs 1–3.1 saved the final epoch and runs 4–6 selected the minimum-validation-loss checkpoint. Run 7 evaluated run 6. The [derived run table](../results/analysis/cnn_runs.csv) includes training accuracy, losses, batch sizes, learning rates, and checkpoint details. The [learning curves](../results/analysis/cnn_learning_curves.png) mark the selected epoch for each run. The [training code](../src/cnn) and [original tuning table](../results/cnn/tuning_table.csv) record the configurations and reported validation metrics.

![Validation accuracy, balanced accuracy, and ROC AUC shown separately for whole photos and crops](../results/analysis/cnn_validation_metrics.png)

- **Training behavior.** Run 1's training loss fell to roughly .143 while validation loss rose from a minimum of .260 to .362, consistent with late overfitting. Run 2's chance-level AUC shows that class weighting alone did little to improve discrimination in this run. Run 3's loss stayed near .693 and AUC was .500, consistent with optimization failure. The larger input also enlarged the flatten head more than fourfold and forced a smaller batch. With those settings held fixed in run 3.1, reducing Adam's learning rate from .001 to .0001 improved ranking to .870 AUC. The history supports a learning-rate explanation for the recovery. It does not record activations that could establish dead ReLUs.
- **Ranking and operating point.** Run 4 ranked positives above negatives well enough to reach .940 ROC AUC, yet labeled every validation photo positive at 0.5. Its 87.7% accuracy equaled the majority-class baseline and its 50.0% balanced accuracy reflected zero specificity. Its low and unstable training accuracy is consistent with difficult optimization under the combined changes. Augmentation, class weighting, dropout, and L2 complicate comparisons of train and validation gaps. The observed gap alone cannot identify the cause.
- **Crops and parameter efficiency.** Cropping preserved more target detail but also changed the prediction unit, class mix, input size, and batch size. The improvement from run 4 to run 5 therefore combines several differences. Runs 5 and 6 share the crop task. Run 6 gained **2.6 points of validation balanced accuracy with 61.0% fewer parameters**, and its selected train and validation accuracy differed by about 0.5 points. Global average pooling replaced the large flattened feature vector feeding the dense head. A deeper convolutional stack, BatchNorm, and a plateau-based learning-rate schedule could help represent and optimize features. These changes were introduced together, so their individual effects are uncertain. Run 6's validation loss changed only from .1037 at the chosen epoch to .1055 at the end, consistent with a late plateau. [Crop generation](../src/cnn/make_crops.py) · [Run 6 architecture and schedule](../src/cnn/run6_bigger_model.py)

## 4. Final CNN classification performance

Run 7 applied the run 6 checkpoint. It evaluates photo windows of 400, 650, and 1,000 source pixels at half-window steps and resizes each to 224 × 224. The maximum window score determines the photo prediction. The script selected **0.99** by maximizing balanced accuracy on validation photos and reused it on test. Test crops were thresholded at **0.50**. [Final evaluation procedure](../src/cnn/run7_final_test.py)

| Unit | TP | TN | FP | FN | Accuracy | Balanced accuracy | Precision | Recall | Specificity | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Photo | 46 | 7 | 0 | 4 | 92.98% | 96.00% | 100.00% | 92.00% | 100.00% | 95.83% |
| Crop | 207 | 469 | 5 | 30 | 95.08% | 93.14% | 97.64% | 87.34% | 98.95% | 92.20% |

The counts were transcribed from the saved [photo](../results/cnn/run7_final_test/confusion_matrix_photos.png) and [crop](../results/cnn/run7_final_test/confusion_matrix_crops.png) matrices. The script calculates all rates from these counts. Balanced accuracy averages recall and specificity. The measured photo specificity reflects **seven of seven** negatives, all in one patch. Crops drawn from the same photo or mushroom share content, so their results describe crop-level behavior and provide limited independent evidence about whole-photo generalization. [Derived test metrics](../results/analysis/cnn_test_metrics.csv)

## 5. Final YOLO detection performance

| Box precision | Box recall | mAP@50 | mAP@50–95 |
|---:|---:|---:|---:|
| 73.52% | 65.40% | 72.21% | 48.56% |

The saved test evaluation used `best.pt` at 960 px on a GTX 1650. The evaluation script identifies the selected variant as YOLO11s. Box precision measures the share of predictions matched to annotated targets at the evaluator's operating point, and box recall measures the share of annotated targets recovered. IoU is intersection divided by union for a predicted box and an annotation. AP summarizes precision and recall as confidence varies. Here there is one target class. mAP@50 uses IoU 0.50, and mAP@50–95 averages over IoU thresholds from 0.50 to 0.95 in increments of 0.05. The **23.65-point** decrease shows how performance changes when tighter agreement with the annotation is required. [Saved test JSON](../results/yolo/test_eval/test_metrics.json) · [Derived detector table](../results/analysis/yolo_test_metrics.csv) · [Precision–recall curve](../results/yolo/test_eval/BoxPR_curve.png)

Confidence is the detector's score used to rank or filter predictions. IoU measures geometric agreement. The recorded **0.25** confidence belongs to the separate annotated-image export. The evaluator's saved aggregate precision and recall come from its metric calculation. The test F1 curve peaks around **.69 at .318 confidence**, which describes a test-set curve and should not be used to select a deployment threshold. The saved box confusion matrix has 217 matched boxes, 20 unmatched annotations, and 1,687 unmatched predictions at its plotting settings. Those background entries count detections or annotations. The artifact does not record the matrix's operating settings, so its counts cannot reconstruct the reported precision and recall or a photo-level matrix. [Evaluation code](../src/yolo/predict.py) · [F1–confidence curve](../results/yolo/test_eval/BoxF1_curve.png) · [Box confusion matrix](../results/yolo/test_eval/confusion_matrix.png)

## 6. CNN versus YOLO

| Requirement | Custom CNN | Fine-tuned YOLO |
|---|---|---|
| Learn the project task | Learns binary appearance from scratch, ultimately with box-informed crops | Starts with COCO-pretrained features and learns one-class box detection |
| Process a photo | Runs a classifier over overlapping windows and takes the highest score | Evaluates a resized frame and returns box locations and confidence scores with overlap suppression |
| Find a cluster | A strong response from one window can flag the photo. The heatmap indicates where the model responded | Each instance must have its own sufficiently accurate detection to count toward box recall |
| Score errors | One presence decision per photo in the whole-photo test | Counts unmatched predictions, missed targets, and box agreement |
| Best fit in this project | Screen still photos for possible presence | Show where mushrooms are in a photo or drone frame |

The native metrics describe different outcomes. A picture marked present can be a correct CNN prediction even when YOLO finds only one mushroom in that picture and misses several neighboring annotations. Photo precision measures correct positive photos, while box precision measures correctly matched detections. CNN balanced accuracy weights the two photo classes equally. YOLO mAP summarizes ranked detections and rewards geometric overlap. These measurements do not establish an overall model ranking. [Derived comparison table](../results/analysis/model_comparison.csv)

## 7. Observable failure patterns and limitations

- **CNN crop examples.** Brown or beige leaves and pale bark appear among the false positives. Some misses show side-on or blurry caps and mushrooms near crop edges. Several mistakes represent crops of the same mushrooms. These examples show where the classifier struggled and do not estimate the frequency of each failure mode. [False-positive crops](../results/cnn/run7_final_test/false_positives_crops.png) · [False-negative crops](../results/cnn/run7_final_test/false_negatives_crops.png) · [Original error notes](../docs/cnn.md#errors-test-crops)
- **YOLO matched and missed instances.** In the first montage, `20261025_114405_eddie.jpg` shows a predicted box close to the single annotated mushroom. In `20261025_114413_eddie.jpg`, the prediction montage shows a box by the lower mushroom while the ground-truth montage includes nearby small targets above it that are unmarked in the prediction panel. This illustrates both useful presence evidence and incomplete cluster coverage. [Ground-truth montage](../results/yolo/test_eval/val_batch0_labels.jpg) · [Prediction montage](../results/yolo/test_eval/val_batch0_pred.jpg)
- **YOLO extra and imprecise boxes.** In `20261025_114340_eddie.jpg` the prediction montage includes a large box over the lower-right textured patch where the label montage shows no corresponding annotation. The prediction outline around the more prominent cap also differs from the annotation. These are visual observations relative to the labels. The rendered examples cannot establish exact IoU, duplicate rates, or recall by target size. [Ground-truth montage](../results/yolo/test_eval/val_batch0_labels.jpg) · [Prediction montage](../results/yolo/test_eval/val_batch0_pred.jpg)

The prevalence of small boxes and the examples of missed nearby mushrooms motivate a size-stratified analysis, but the available montages cannot quantify the effect. Geographic concentration, repeated views, one forest visit, and few negatives constrain both models' generalization claims.

## 8. Practical deployment suitability

The drone streams frames to a laptop, where YOLO can overlay coordinates for the operator. Missing all instances in a frame can remove guidance, and extra boxes can direct attention to clutter. Gradio uses 960 px YOLO at **0.50** for photos and video, while the webcam and drone use **0.70**. Raising the confidence cutoff removes weaker detections, including some true targets. There are no matching indoor measurements to quantify that trade-off. [Gradio implementation](../app/gradio/app.py) · [Box settings](../src/yolo/boxes.py) · [Drone code](../app/drone/fly.py) · [Webcam code](../app/drone/webcam.py)

The CNN still-image demo uses a **0.99** presence threshold, adds a 250 px window to the tested scales, and moves by one-third of a window instead of one-half. That produces more classifier inputs. Its heatmap tint also uses a separate **0.95** display threshold. The CNN test notes give about one second per photo, while app notes give roughly four to six seconds. The repository has no comparable end-to-end timing on identical hardware and inputs, so these descriptions do not establish a speed ratio. [Demo heatmap](../src/cnn/heatmap.py) · [CNN timing notes](../docs/cnn.md#limitations) · [App timing notes](../docs/app.md#good-to-know)

## 9. Conclusions

The strongest controlled-looking CNN transition is the learning-rate change between runs 3 and 3.1. The strongest crop result is run 6, which improved validation balanced accuracy while shrinking the parameter count. Its held-out photo test supports using it to flag mushroom presence in similar still photos, with limited evidence for performance on new negative backgrounds. YOLO fits the live demo's need for box locations. Its weaker performance under tighter overlap criteria and the visible missed instances make localization quality and cluster coverage useful targets for further analysis.

## 10. Pending evidence and possible additional analysis

**YOLO11n, YOLO11s, and YOLO11m.** The team trained these variants, but their run logs are pending. Request the saved epoch histories, resolved training settings, checkpoint metadata, parameter counts, and any timing logs. Compare their validation metrics on matching splits and settings, then use the recorded validation evidence to explain the final checkpoint selection. A lower score for a larger model alone cannot identify overfitting. [Training entry point](../src/yolo/train.py)

**Same-photo CNN–YOLO comparison.** Request existing filename-keyed YOLO validation and test box exports, including explicit coverage of photos with zero detections, and CNN photo scores or decisions. A positive YOLO photo has at least one box above the selected threshold. Choose any new threshold on validation data, hold it fixed on test, and confirm the same 57 test filenames. Report the same six photo metrics and confusion counts. With both per-photo outputs, analyze paired disagreements and break them down by instance count. Saved YOLO coordinates also allow one-to-one matching for missed, duplicate, or imprecise boxes by relative size. A latency comparison is possible if existing logs cover the same hardware, inputs, and timing boundaries.
