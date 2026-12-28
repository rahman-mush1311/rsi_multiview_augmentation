<div align="center">
 
# Rethinking Data Augmentation for Multi-View Underwater Species Dataset
### A Data-Centric Analysis of Feature Space
 
**Mushfika Sharmin Rahman · Greg Hamerly**
Baylor University · CVPR Workshops (CVPRW) 2026
 
[📄 Paper (CVF Open Access)](https://openaccess.thecvf.com/content/CVPR2026W/AI4RWC/papers/Rahman_Rethinking_Data_Augmentation_for_Multi-View_Underwater_Species_Dataset_A_Data-Centric_CVPRW_2026_paper.pdf))
 
</div>

## Why this matters

Despite advances in computer vision, models often struggle in specialized domains such as medical imaging and microscopy due to limited data, class imbalance, and domain shifts. While prior research has primarily focused on model-centric solutions, the role of data variation in representation quality remains relatively underexplored.

Data augmentation helps mitigate overfitting, but its effectiveness is domain-dependent, and excessive transformations may distort meaningful object characteristics. Meanwhile, controlled imaging datasets often contain natural variations in viewpoint, illumination, and pose, raising the question of whether synthetic augmentation is necessary when such diversity already exists.

We hypothesize that natural multi-view diversity can provide greater representational stability than synthetic augmentation in controlled imaging settings. To investigate this, we curated a multi-view ostracod dataset spanning different life stages in collaboration with environmental scientists.

<table>
  <tr>
    <td align="center"><img src="assets/dataset_lifestages.png" width="500"></td>
  </tr>
  <tr>
    <td align="center"><sub>Each row corresponds to one class, and the three images
    in each row show different views of the same object instance.</sub></td>
  </tr>
</table>

## Contribution

- We study whether transformation-based augmentation preserves object representation as effectively as real multi-view observations in a controlled imaging setting, using a curated multi-view ostracod dataset spanning multiple life stages.

- We propose the **Relative Similarity Index (RSI)**, a metric for quantifying augmentation-induced representational disruption relative to natural multi-view
  variation in pretrained embedding spaces.
- We analyze representation stability in frozen pretrained feature spaces using both a CNN backbone (ResNet50) and a transformer backbone (ViT-B/16) under natural
  multi-view sampling and transformation-based augmentation.
- We compare single-view, augmentation-based, and multi-view object representation strategies for ostracod life-stage classification under unseen-object evaluation.

## Method

We compare real multi-view observations and synthetic augmentations using frozen pretrained embeddings, downstream life-stage classification, and a proposed centroid-based Relative Similarity Index (RSI).

\<p align="center">   \<img src="assets/pipeline_overview\.png" width="500"> \</p> \<p align="center">\<sub>Real or augmented image embeddings are extracted using a frozen pretrained backbone and mean-pooled into object-level representations for classification using linear or shallow MLP probes.\</sub>\</p>

### Feature extraction

We use two frozen ImageNet-pretrained backbones: ResNet50 (2048-dimensional embeddings) and ViT-B/16 (768-dimensional CLS embeddings). Both are used without fine-tuning to assess representation strategies independently of backbone optimization.

### Training strategies

- **Single-view (SV):** Uses the embedding of the median-indexed reference image.
- **Single-view with augmentation (SV+Aug):** Mean-pools reference and augmented embeddings using rotation, brightness, contrast, flipping, Gaussian blur, and random cropping at varying intensities.
- **Multi-view (MV):** Mean-pools embeddings of all real views without augmentation.

Validation and testing for SV+Aug use only clean reference embeddings.

### Measuring representation stability (RSI)

We quantify similarity in the pretrained embedding space using cosine similarity. Rather
than treating a single reference embedding as the anchor representation of an object, we
define an object-level centroid using all available real views:

```
c(y) = (1 / |V(y)|) · Σ f(x)        over all real views x in V(y)
```

For each object we define three similarity terms, all cosine similarities against that
centroid:

| Term | What it measures |
|---|---|
| `S_view(y)` | **Natural view similarity** — how tightly the real views of an object cluster around its centroid |
| `S_aug(y)` | **Transformation similarity** — how well the embeddings of transformed observations remain aligned with the centroid of the original object |
| `S_inter(y)` | **Inter-age-group similarity** — the similarity between the centroid of object *y* and the centroids of objects from different age groups |

The centroid-based Relative Similarity Index is then:

```
              S_aug(y) − S_inter(y)
RSI(y)  =  ───────────────────────────
             S_view(y) − S_inter(y)
```

This ratio compares the similarity of augmented samples to that of real views, while
normalizing both relative to the background similarity across different objects.

| Value | Interpretation |
|---|---|
| `RSI ≈ 1` | Transformed samples preserve identity at a level similar to natural multi-view variation |
| `RSI < 1` | Transformed samples are more disruptive than natural viewpoint and lighting changes |
| `RSI ≈ 0` | Transformed samples approach the inter-age-group similarity baseline |
| `RSI > 1` | Transformed samples are less disruptive than natural viewpoint changes |

We exclude objects where `S_view(y) − S_inter(y) < δ` (with `δ = 0.05`), as these objects
lack sufficient identity signal in the pretrained feature space for meaningful RSI
computation.

## Result Analysis

For each backbone and strategy, we report the best-performing probe among the linear
and MLP classifiers.

| Backbone | Strategy | Acc. | M-F1 | Prec. | Rec. |
|---|---|---|---|---|---|
| ResNet50 | SV (Linear) | 80.65 | 63.74 | 65.36 | 66.86 |
| ResNet50 | SV+Aug (MLP) | 82.87 | 68.65 | 67.12 | 70.86 |
| ResNet50 | **MV (MLP)** | **91.94** | **87.10** | **92.77** | **85.20** |
| ViT-B/16 | SV (MLP) | 80.53 | 63.36 | 64.76 | 66.86 |
| ViT-B/16 | SV+Aug (Linear) | 82.37 | 75.39 | 79.22 | 74.32 |
| ViT-B/16 | **MV (Linear)** | **91.94** | **88.00** | **94.35** | **85.20** |

Multi-view representation consistently yields the strongest performance across both
backbones. For ResNet50, MV improves macro-F1 to 87.10, compared with 63.74 for SV and
68.65 for SV+Aug. A similar trend is observed for ViT-B/16, where MV achieves 88.00
macro-F1, substantially outperforming SV+Aug (75.39) and SV (63.36).

### Is the gap just sample diversity?

Since MV uses multiple real views while SV+Aug transforms a single reference image, the
performance gap may partly reflect differences in sample diversity. We conduct a
controlled experiment in which both strategies use the same number of views per object.

Even with matched sample counts, MV consistently outperforms all SV+Aug settings across
both backbones. For ViT-B/16, the best SV+Aug (Low level) reaches 82.58 ± 3.10 accuracy
and 66.64 ± 3.26 macro-F1. For ResNet50, the best SV+Aug (Low level) attains
79.03 ± 1.61 accuracy and 63.47 ± 1.84 macro-F1. Furthermore, across both backbones
performance degrades with higher augmentation intensity.

### Why is the task challenging?

<p align="center">
  <img src="assets/tsne_embeddings.png" width="800">
</p>
<p align="center"><sub>t-SNE visualization of training-split embeddings extracted from
frozen ResNet50 and ViT-B/16 backbones, colored by life-stage class.</sub></p>

Non-ostracod samples form clearly separated clusters, while the four ostracod age groups
overlap substantially in a shared central region, with ViT-B/16 showing somewhat better
inter-class separation. This tight overlap between age groups in feature space indicates
that the classification task is challenging and suggests that augmentation, shifting
embeddings even slightly, could push them across adjacent age-group boundaries.

### Which augmentations disrupt object identity?

<p align="center">
  <img src="assets/rsi_heatmap.png" width="800">
</p>
<p align="center"><sub>RSI across augmentation types and intensities for ResNet50 and ViT-B/16. Values near 1 indicate similarity to natural multi-view variation, while lower or negative values indicate greater representational disruption.</sub></p>

Brightness adjustment and mild blur yield RSI values near 1, whereas strong rotation and aggressive cropping cause substantial representational disruption. Although ViT-B/16 is generally more robust, both backbones exhibit similar trends.

Pretraining biases may partly explain these differences, particularly the relative tolerance to cropping over rotation. Therefore, RSI should be interpreted as a diagnostic within a specific pretrained feature space. Nevertheless, aggressive cropping (keep 50%) yields negative RSI for both backbones, showing that inherited augmentation invariance does not guarantee representational stability.

## Limitations

Our study is limited to a controlled multi-view imaging setup, and the findings may not
fully transfer to unconstrained real-world data with stronger background and pose
variation. In addition, we focus on frozen ResNet50 and ViT-B/16 features with
lightweight probes. Future work will explore whether the same trends hold under backbone
fine-tuning, unconstrained environments, and a broader range of architectures.
Additionally, we plan to use RSI as an augmentation selection criterion to discard
destructive samples and retain transformations that maintain object representation.
