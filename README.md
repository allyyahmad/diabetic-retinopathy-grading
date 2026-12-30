# Diabetic Retinopathy Grading: Transfer Learning on a CPU

Grading retinal fundus photographs into the five diabetic retinopathy (DR) severity levels, *Healthy → Mild → Moderate →
Severe → Proliferative*. The project starts with an audit that removes duplicate and contradictory images, then compares
frozen ImageNet features against end-to-end fine-tuning. It reports the metrics a screening programme would use and
checks where the model looks with Grad-CAM. Everything runs on a laptop CPU.

> **Not a medical device.** This is an educational project. It must not be used for diagnosis or treatment decisions.

![Test-set evaluation: confusion matrix, per-grade recall, referable-DR ROC](assets/test_evaluation.png)

## Results (held-out test set, 391 images)

| Model | QWK | Accuracy | Macro-F1 | Referable sens. / spec. | Referable AUC |
|---|---:|---:|---:|---:|---:|
| ResNet-50 (frozen) + logistic regression | 0.768 | 0.706 | 0.583 | 0.874 / 0.900 | 0.964 |
| EfficientNet-B0 (frozen) + logistic regression | 0.794 | 0.714 | 0.595 | 0.905 / 0.886 | 0.959 |
| ConvNeXt-Tiny (frozen) + logistic regression | 0.799 | **0.729** | **0.630** | 0.889 / 0.905 | 0.968 |
| **ResNet-18, fine-tuned** | **0.812** | 0.688 | 0.588 | 0.853 / **0.955** | **0.985** |

*QWK* is quadratic weighted kappa, the standard DR-grading metric. *Referable DR* means moderate or worse: the
"refer to an ophthalmologist" decision.

- **Fine-tuning gives the best ordinal agreement and screening ranking.** It has the highest QWK and a referable-DR AUC of
  0.985. Healthy eyes are recognised almost perfectly (any-DR AUC 0.998, Healthy recall 149/150).
- **Frozen ConvNeXt features are better on exact grades.** They mix up Moderate and Mild less often (Moderate recall 54 %
  vs 34 %).
- **Moderate is the hard grade.** The fine-tuned model calls 41 of 126 Moderate images Mild. Overall, 22 % of test
  images are off by one grade and 9 % by two or more.

## The data audit

The dataset has 2,750 preprocessed 256×256 images. Before modelling, every image is hashed (MD5) to find exact copies and
compared by 32×32 thumbnail correlation to find near-copies. Linked images are then merged into groups with union-find.

| Finding | Count |
|---|---:|
| Duplicate / near-duplicate groups | 110 (225 images) |
| …of which the copies carry **different grades** | 29 groups (60 images) |
| Unique images kept (conflicting groups dropped, one copy per group) | **2,606** |
| Train / validation / test (stratified, over unique images) | 1,824 / 391 / 391 |

Without this step, copies of the same eye would sit in both the training and test sets and inflate every score.

![Duplicate images filed under different grades](assets/label_conflicts.png)

## Approach

1. **Frozen features + logistic regression.** ResNet-50, EfficientNet-B0 and ConvNeXt-Tiny serve as fixed feature
   extractors (flip-averaged, cached to disk). Each feeds a class-balanced multinomial logistic regression whose `C` is
   tuned by 5-fold CV on the training set.
2. **Fine-tuning ResNet-18 end to end.**
   - Augmentation: flips, rotations up to 180°, resized crops, brightness/contrast jitter.
   - Loss: class-weighted cross-entropy with label smoothing.
   - Optimiser: AdamW with cosine decay for 10 epochs.
   - The best epoch is chosen by validation QWK. Test-time augmentation averages three flips.
3. **Evaluation once on the test set** for every model: QWK, accuracy, macro-F1, per-grade recall, and referable-DR
   sensitivity, specificity and ROC-AUC.
4. **Grad-CAM** on correctly graded test images of each grade.

| Training curves | Grad-CAM |
|---|---|
| ![Training loss and validation metrics](assets/training_curves.png) | ![Grad-CAM heatmaps for each grade](assets/gradcam.png) |

**Reading the Grad-CAM.** For the Healthy and Severe examples the model looks at the retina and the lesion area. For the
Moderate example it is driven largely by the optic disc. So the model has not been shown to rely on lesions alone. Grad-CAM
here is a sanity check, not proof.

## Limitations and next steps

**Limitations**
- **One preprocessed dataset:** scores on raw images from other cameras and populations will be lower.
- **Rare grades are small:** the test set has only 25 Severe and 39 Proliferative images.
- **Label noise:** the conflicting duplicates show that the reference grades themselves are imperfect.
- **CPU budget:** training ran for 10 epochs on a laptop CPU.
- **Untuned referral threshold:** it is fixed at 0.5.

**Next steps**
- **Tune the referral threshold** on the validation set for a target sensitivity, such as 95 %.
- **Use an ordinal loss** (CORAL or regression on the grade).
- **Ensemble** the fine-tuned network with the ConvNeXt-feature model, since their errors differ.
- **Fine-tune a larger backbone at higher resolution** on a GPU, then validate on an external set such as APTOS or
  Messidor-2.

## Run it

```bash
pip install -r requirements.txt
kaggle datasets download -d sachinkumar413/diabetic-retinopathy-dataset
unzip diabetic-retinopathy-dataset.zip -d data
# data/ must contain the five folders: Healthy, Mild DR, Moderate DR, Severe DR, Proliferate DR
jupyter notebook diabetic_retinopathy_grading.ipynb
```

On an 8-core laptop CPU, the full run takes about an hour. Most of that is the 10 fine-tuning epochs (about 5 minutes
each). Frozen features are cached in `features/` after the first run.

## Data

The data is the [Diabetic Retinopathy Dataset](https://www.kaggle.com/datasets/sachinkumar413/diabetic-retinopathy-dataset)
by Sachin Kumar: 2,750 preprocessed fundus images derived from public DR screening datasets. It is licensed as
"Database: Open Database, Contents: © Original Authors", so the images are not redistributed here. The figures show a
handful for illustration.

## Licence

The code is released under the [MIT Licence](LICENSE).
