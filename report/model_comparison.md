# Craterellus model comparison

**Claudia · Deep Learning final project**

## 1. Objective and scope

The project uses a custom CNN to screen photos for suppilovahvero (*Craterellus tubaeformis*) and a fine-tuned YOLO detector to locate individual mushrooms. This analysis uses the team's saved training histories, test results, annotations, and prediction examples to explain where each approach is useful and what the evidence supports. Eddie developed the CNN, Sasha trained and evaluated YOLO, Zoi contributed the verified annotations, and Benjamin handled preprocessing and storage. Eddie and Sasha shared responsibility for the split.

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

![CNN parameter counts and validation scores, separated by prediction unit](../results/analysis/cnn_architecture_comparison.png)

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

![Final YOLO box precision, recall and average precision at different overlap requirements](../results/analysis/yolo_detection_performance.png)

## 6. CNN versus YOLO

| Requirement | Custom CNN | Fine-tuned YOLO |
|---|---|---|
| Learn the project task | Learns binary appearance from scratch, ultimately with box-informed crops | Starts with COCO-pretrained features and learns one-class box detection |
| Process a photo | Runs a classifier over overlapping windows and takes the highest score | Evaluates a resized frame and returns box locations and confidence scores with overlap suppression |
| Find a cluster | A strong response from one window can flag the photo. The heatmap indicates where the model responded | Each instance must have its own sufficiently accurate detection to count toward box recall |
| Score errors | One presence decision per photo in the whole-photo test | Counts unmatched predictions, missed targets, and box agreement |
| Best fit in this project | Screen still photos for possible presence | Show where mushrooms are in a photo or drone frame |

The native metrics describe different outcomes. A picture marked present can be a correct CNN prediction even when YOLO finds only one mushroom in that picture and misses several neighboring annotations. Photo precision measures correct positive photos, while box precision measures correctly matched detections. CNN balanced accuracy weights the two photo classes equally. YOLO mAP summarizes ranked detections and rewards geometric overlap. These measurements do not establish an overall model ranking. [Derived comparison table](../results/analysis/model_comparison.csv)

![Final CNN photo-level results and YOLO box-level results shown in separate panels](../results/analysis/cnn_vs_yolo.png)

## 7. Observable failure patterns and limitations

- **CNN crop examples.** Brown or beige leaves and pale bark appear among the false positives. Some misses show side-on or blurry caps and mushrooms near crop edges. Several mistakes represent crops of the same mushrooms. These examples show where the classifier struggled and do not estimate the frequency of each failure mode. [False-positive crops](../results/cnn/run7_final_test/false_positives_crops.png) · [False-negative crops](../results/cnn/run7_final_test/false_negatives_crops.png) · [Original error notes](../docs/cnn.md#errors-test-crops)
- **YOLO matched and missed instances.** In the first montage, `20261025_114405_eddie.jpg` shows a predicted box close to the single annotated mushroom. In `20261025_114413_eddie.jpg`, the prediction montage shows one visible box within the cluster while other annotated mushrooms, including the lower-left instance, have no visible predicted box. This illustrates both useful presence evidence and incomplete cluster coverage. [Ground-truth montage](../results/yolo/test_eval/val_batch0_labels.jpg) · [Prediction montage](../results/yolo/test_eval/val_batch0_pred.jpg)
- **YOLO extra and imprecise boxes.** In `20261025_114340_eddie.jpg` the prediction montage includes a large box over the lower-right textured patch where the label montage shows no corresponding annotation. The prediction outline around the more prominent cap also differs from the annotation. These are visual observations relative to the labels. The rendered examples cannot establish exact IoU, duplicate rates, or recall by target size. [Ground-truth montage](../results/yolo/test_eval/val_batch0_labels.jpg) · [Prediction montage](../results/yolo/test_eval/val_batch0_pred.jpg)

![The same held-out photo with the original ground-truth and prediction overlays](../results/analysis/detection_failure_example.png)

The prevalence of small boxes and the examples of missed nearby mushrooms motivate a size-stratified analysis, but the available montages cannot quantify the effect. Geographic concentration, repeated views, one forest visit, and few negatives constrain both models' generalization claims.

## 8. Practical deployment suitability

The drone streams frames to a laptop, where YOLO can overlay coordinates for the operator. Missing all instances in a frame can remove guidance, and extra boxes can direct attention to clutter. Gradio and the drone both use 960 px YOLO at **0.50** for photos, video and the live stream. A higher cutoff would remove weaker detections, including some true targets, so 0.50 favours finding mushrooms over avoiding the odd look-alike. There are no matching indoor measurements to quantify that trade-off. [Gradio implementation](../app/gradio/app.py) · [Box settings](../src/yolo/boxes.py) · [Drone code](../app/drone/fly.py)

The CNN still-image demo uses a **0.99** presence threshold, adds a 250 px window to the tested scales, and moves by one-third of a window instead of one-half. That produces more classifier inputs. Its heatmap tint also uses a separate **0.95** display threshold. The CNN test notes give about one second per photo, while app notes give roughly four to six seconds. The repository has no comparable end-to-end timing on identical hardware and inputs, so these descriptions do not establish a speed ratio. [Demo heatmap](../src/cnn/heatmap.py) · [CNN timing notes](../docs/cnn.md#limitations) · [App timing notes](../docs/app.md#good-to-know)

## 9. Conclusions

- **CNN versus CNN.** Run 6 performed best on the shared crop validation task, with 96.4% balanced accuracy and .994 ROC AUC. Global average pooling reduced the dense input. BatchNorm, the deeper convolutional stack, and the learning-rate schedule changed alongside it, so the improvement belongs to the combined configuration.
- **YOLO versus YOLO.** YOLO11s was the selected detector and achieved the highest recorded validation mAP@50–95, at 60.44%. Its lead over the later nano run was only 0.36 points. The medium run took substantially longer and achieved a lower peak on this validation split. The runs differ in batch size and the nano history comes from a repeat experiment, so these results support the choice without isolating an architectural effect.
- **Final CNN versus final YOLO.** The custom CNN learns presence from crops and collapses many window scores into one photo decision. The pretrained detector learns individual boxes and can partly succeed on a cluster while missing other mushrooms. Their test metrics characterize those separate outcomes.
- **Drone deployment.** YOLO is the better fit for the project's live drone interface because it gives the operator a location and confidence for each reported mushroom. The CNN is useful for screening still photos. The held-out test and saved examples establish useful detection behavior and missed instances. They do not measure indoor generalization or a controlled speed advantage.

## 10. YOLO variant validation and remaining limitations

The published YOLO11 detectors share a multi-scale detection design. The standard configuration uses the same depth multiplier for n, s and m (0.50), while the width multiplier increases from 0.25 to 0.50 to 1.00 and the channel cap changes from 1,024 to 512 for m. The standard 80-class COCO models at 640 px have the following published specifications. These are reference configurations and benchmark results. Our single-class detector was evaluated at 960 px, so its fine-tuned sizes, compute, and validation performance require the project run evidence. [Ultralytics YOLO11 specifications](https://docs.ultralytics.com/models/yolo11/#performance-metrics)

| Standard variant | Parameters | FLOPs at 640 px | Published COCO validation mAP@50–95 |
|---|---:|---:|---:|
| YOLO11n | 2.6 M | 6.5 B | 39.5% |
| YOLO11s | 9.4 M | 21.6 B | 47.0% |
| YOLO11m | 20.1 M | 68.1 B | 51.5% |

![Standard model parameters and FLOPs from Ultralytics, independent of the Craterellus experiments](../results/analysis/yolo_standard_architecture.png)

### Project runs

Sasha uploaded the small and medium runs in `49670b7` and recovered the nano training history by running a subsequent experiment, uploaded in `9e79d0e`. The nano log is dated December 6, 2026. The small and medium logs are dated November 28 and 29. Each folder includes `results.csv`, `args.yaml`, `run_info.json`, epoch and confidence plots, and confusion matrices. The uploads contain no console logs or fine-tuned model summaries. [Nano recovery run](../results/yolo/training/yolo11n) · [Small run](../results/yolo/training/yolo11s) · [Medium run](../results/yolo/training/yolo11m)

The table samples each run at its highest logged **validation** mAP@50–95. Ultralytics 8.4.190 detection fitness uses this metric for best-checkpoint selection. The epoch is inferred from the CSV, while the metadata names the usual `best.pt` output. Precision, recall, and mAP@50 come from the same epoch. The best logged mAP@50 can occur separately. Elapsed time is the last cumulative timestamp in each CSV. The held-out test numbers remain in section 5. [Derived variant table](../results/analysis/yolo_variant_comparison.csv)

| Variant | Batch argument | Logged epochs | Elapsed | Peak epoch | Box precision | Box recall | mAP@50 | mAP@50–95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO11n · later run | Auto | 100 | 41.0 min | 89 | 81.31% | 75.42% | 84.30% | 60.07% |
| YOLO11s · selected | 4 | 100 | 96.4 min | 95 | 83.18% | 78.67% | 83.96% | 60.44% |
| YOLO11m | 1 | 100 | 257.1 min | 83 | 85.94% | 72.44% | 84.86% | 59.76% |

![Peak mushroom validation mAP and published standard model parameter counts](../results/analysis/yolo_variant_comparison.png)

**Comparability.** The logged setup matches on 960 px input, GTX 1650, seed 0, pretrained weights, 100 planned epochs, patience 30, and `dataset/yolo/data.yaml` with `split: val`. The evaluation is consistent with the shared validation split, but the per-run data YAML and file manifest or hash were not archived, so exact file identity across runs is unverified. Batch arguments differ. Nano used automatic sizing and its resolved batch size is unavailable. The shared augmentation configuration includes mosaic at 1.0, closed for the final 10 epochs, horizontal flip at 0.5, HSV jitter, translation and scaling. MixUp and CutMix were disabled. Sasha confirmed that he did not explicitly freeze layers and all three configs record `freeze: null`. The trainer can still freeze its built-in DFL component. No custom architecture modification is documented, and the published COCO parameter counts remain reference specifications. [Nano settings](../results/yolo/training/yolo11n/args.yaml) · [Small settings](../results/yolo/training/yolo11s/args.yaml) · [Medium settings](../results/yolo/training/yolo11m/args.yaml)

**Optimization.** All three record `optimizer: auto`, three warmup epochs and a non-cosine schedule. The YAML `lr0` of .01 is a configured value. The logged first parameter group peaks near .00195–.00196 and ends near .00004 in each run, so the YAML value alone cannot establish the effective optimizer settings. The logs do not explicitly name the auto-selected optimizer. Both box losses and validation mAP improved substantially over training. Late training box loss continued downward while validation loss fluctuated or rose from its minimum. For medium, mAP@50–95 peaked at epoch 83 and ended 2.32 points lower. These are signs of a late training–validation divergence, but the differing batches, single runs, and changing augmentation leave its cause uncertain. Medium learned substantially, so the lower peak does not establish underfitting or prove capacity-driven overfitting. [Learning histories](../results/yolo/training)

![Validation mAP over training and paired train and validation box loss during the final 61 epochs](../results/analysis/yolo_learning_curves.png)

**Selection.** Small led on peak validation mAP@50–95 by **0.36 points** over the later nano run and **0.68 points** over medium. Small had the highest recall at the selected epochs, whereas medium had higher precision and mAP@50 at those same per-run checkpoints. Medium took about **2.67×** small's logged training time under its batch-1 setup. This supports small as a practical choice when stricter localization and recall are priorities. The margin is descriptive and the later nano result cannot establish what the team saw at the original selection. These durations measure whole training runs and do not estimate drone inference latency. [Evaluation entry point](../src/yolo/predict.py)

**Same-photo CNN–YOLO comparison.** Request existing filename-keyed YOLO validation and test box exports, including explicit coverage of photos with zero detections, and CNN photo scores or decisions. A positive YOLO photo has at least one box above the selected threshold. Choose any new threshold on validation data, hold it fixed on test, and confirm the same 57 test filenames. Report the same six photo metrics and confusion counts. With both per-photo outputs, analyze paired disagreements and break them down by instance count. Saved YOLO coordinates also allow one-to-one matching for missed, duplicate, or imprecise boxes by relative size. A latency comparison is possible if existing logs cover the same hardware, inputs, and timing boundaries.

## 11. Team, challenges and reflections

### Division of tasks

| Member | Main tasks |
|---|---|
| Benjamin | Photo collection, preprocessing pipeline (HEIC to JPG, naming, `catalog.csv`), video pipeline and R2 storage |
| Zoi | Labelling of 399 photos (1,533 boxes) in CVAT, labelling guidelines and label checks and demo terrarium |
| Eddie | Repository setup, photo collection, leakage-aware split with Sasha, custom CNN (runs 1 to 7 and the sliding window), Gradio app, Tello drone with PS5 control, README and docs |
| Sasha | Leakage-aware split with Eddie, YOLO11 n, s and m training, model selection and test evaluation |
| Claudia | Model comparison analysis, figures and this report |
| Everyone | Presentation and live demo |

### Active and passive participation

All five members were active and contributed to the project. There were no passive members.

### Challenges

- **Tiny mushrooms.** A mushroom is about 13 × 11 px in a 224 px photo. CNN runs 1 to 4 stayed at guessing level so 50%. Training on crops around each mushroom fixed this.
- **Unbalanced classes.** 349 mushroom photos against 48 empty ones made accuracy a bit misleading. We used balanced accuracy, class weights and two empty crops per mushroom crop.
- **Near-duplicate photos.** Many photos show the same spot. Photos within 3 m form one patch and no patch is in two splits. One large patch still makes up much of validation and test.
- **Hardware.** YOLO trained on a 4 GB GPU with batch size 4. TensorFlow and PyTorch could not share the GPU in one app, so the app runs Keras on the PyTorch backend.
- **Drone demo.** The Tello Wi-Fi has no internet so the demo had to run offline. A YOLO fine-tuned on the demo room did not find real mushrooms so the drone uses the forest model at confidence 0.5.
- **Working in parallel.** Five people worked on separate feature branches with pull requests into development and main and with shared data storage (R2 Cloudflare).

### Teamwork reflections

Clear roles, one shared split and pull requests kept our work consistent and everyone helped where it was needed. Both models use the same data and split which made the comparison fair. Next time we would collect more empty photos and look-alikes and photograph more than one forest so the environment changes a bit.

### Data ethics

All photos show only forest floor taken by the team in a public forest. No people or personal information appear in any photo or video.
