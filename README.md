<div align="center">
 
# Rethinking Data Augmentation for Multi-View Underwater Species Dataset
### A Data-Centric Analysis of Feature Space
 
**Mushfika Sharmin Rahman · Greg Hamerly**
Baylor University · CVPR Workshops (CVPRW) 2026
 
[📄 Paper (CVF Open Access)](https://openaccess.thecvf.com/content/CVPR2026W/AI4RWC/papers/Rahman_Rethinking_Data_Augmentation_for_Multi-View_Underwater_Species_Dataset_A_Data-Centric_CVPRW_2026_paper.pdf))
 
</div>

## Why this matters

Artificial intelligence has achieved remarkable progress in computer vision, largely
due to the availability of large-scale datasets and advances in high-performance
computing. However, the performance of various vision models often degrades when
applied to specialized real-world domains such as medical imaging and microscopy,
where data are typically limited, imbalanced, and appearance shifts from natural
imaging. Prior work has primarily focused on model-centric solutions, including
improved architectures, fine-tuning strategies, and transfer learning methods to
address the performance gaps across domains. In contrast, relatively limited
attention has been given to examining the role of data for assessing representation
quality.

Data augmentation plays a crucial role in increasing dataset size, serving as a
regularizer method to prevent overfitting. Nevertheless, augmentation strategies
that improve performance on one dataset do not necessarily generalize to another.
Furthermore, excessive augmentation may distort the underlying data distribution,
introducing samples that deviate from physical variations. In controlled real-world
imaging settings, many datasets contain natural variation, such as multi-view,
lighting, and different poses. The need for augmentation in the presence of natural
viewpoint and illumination diversity in the dataset warrants further investigation.

We hypothesize that, in controlled imaging settings with limited background
variation, real multi-view diversity can provide more representational stability
than augmentation. To study this aspect in a controlled imaging setting, we curated
a dataset of multi-view ostracod images spanning different life stages in
collaboration with environmental scientists.

<table>
  <tr>
    <td align="center"><img src="assets/dataset_lifestages.png" width="500"></td>
  </tr>
  <tr>
    <td align="center"><sub>Each row corresponds to one class, and the three images
    in each row show different views of the same object instance.</sub></td>
  </tr>
</table>
