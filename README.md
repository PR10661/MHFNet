<<<<<<< HEAD
# [MHFNet: Mamba-driven Hierarchical Fusion Network for High-Resolution Image Restoration (MM Asia 2026)]
=======
# [MHFNet: Mamba-driven Hierarchical Fusion Network for High-Resolution Image Restoration (MM Asia 2026)]
## Citing  
Please cite our paper(s) if you find this repository useful.
```  
@inproceedings{10.1145/3862739.3863253,
author = {Pang, Rui and Chong, Aixin and Fan, Mingyu and Meng, Guanyu},
title = {MHFNet: Mamba-driven Hierarchical Fusion Network for High-Resolution Image Restoration},
year = {2026},
isbn = {9798400731334},
publisher = {Association for Computing Machinery},
address = {New York, NY, USA},
url = {https://doi.org/10.1145/3862739.3863253},
doi = {10.1145/3862739.3863253},
abstract = {Under strict memory constraints and high-speed inference requirements, high-resolution image restoration remains challenging, particularly regarding how to efficiently model long-range dependencies and preserve fine details. Though diverse efficient attention mechanism designs have alleviated the intensive computation problem of existing models, the massive redundant features and noise information hinder the modeling of long-range dependencies and restrict applicability to megapixel-scale inputs. In this paper, we adopt a hierarchical multi-scale architecture to construct a novel Mamba-driven Hierarchical Fusion Network for high-resolution image restoration, termed MHFNet. To this end, we first design a Multi-scale Selective Attention Feature Extractor (MSAFE), which is dedicated to efficiently capturing global semantic information and local structural details. MSAFE leverages the selective state space mechanism to screen for key features, reducing redundant information and computational complexity. And, it adaptively captures global semantics and local details by leveraging multi-scale and attention mechanisms. Second, to efficiently fuse and recover semantics and details in high-resolution images, we design a Hierarchical Fusion Decoder (HFDecoder) that is matched to the feature extractor. Finally, through extensive experiments on raindrop removal, rain streak removal, and dehazing tasks, MHFNet attains state-of-the-art performance while significantly improving inference efficiency, thereby realizing a more favorable balance between restoration quality and inference speed. The source code is available at .},
booktitle = {Proceedings of the 8th ACM International Conference on Multimedia in Asia},
articleno = {47},
numpages = {7},
keywords = {Deep Learning, Image Restoration, State Space Models, MambaVision},
location = {Hanoi, Vietnam},
series = {MMAsia '26}
}
``` 
>>>>>>> 9cf1109 (Update README.md)
