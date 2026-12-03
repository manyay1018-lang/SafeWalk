# Streetlight Dataset Rights Review and Permission Request

**Status:** Permission not obtained. Draft only; no email has been sent and no dataset files have been downloaded.  
**Candidate reviewed:** [StreetLampPole Computer Vision Dataset](https://universe.roboflow.com/jeong-yeonsu/streetlamppole)

## Dataset identity and provenance

- **Exact project:** StreetLampPole Computer Vision Dataset (Roboflow Universe slug `jeong-yeonsu/streetlamppole`).
- **Creator named by the project:** Jeong Yeonsu. The project citation on the public record names this person as author.
- **Publisher/platform:** Roboflow Universe / Roboflow.
- **Public project facts:** 993 images, four versions, object-detection task, one class named `Damaged`. The project overview says no description has been published.
- **Original image source:** Not identified in the public project record reviewed. No source dataset, photographer, capture location, image-owner statement, or per-image provenance is given there.
- **Annotation source/owner:** The project exposes detection labels, but the record does not say who made the annotations or provide a separate annotation provenance or license statement.

The project page links the creator name to a Roboflow Universe profile, but I found no public creator email or other direct contact detail on the accessible record. Roboflow's own community help states that where a Universe author has not shared contact details, the platform cannot provide those private details; the suggested route is to contact Roboflow/support or ask on its forum. The official Roboflow Terms list **support@roboflow.com** for requests and **legal@roboflow.com** for legal matters. Roboflow support material also uses **help@roboflow.com**. These are platform contacts, not confirmed direct contacts for Jeong Yeonsu; ask support to forward the request or provide an authorized contact route.

Sources: [project record and stated class/size/creator/publisher](https://universe.roboflow.com/jeong-yeonsu/streetlamppole); [Roboflow help discussion about contacting Universe authors](https://discuss.roboflow.com/t/how-to-contact-universes-dataset-author/116); [Roboflow Terms and contact details](https://roboflow.com/terms); [Creative Commons BY 4.0 deed](https://creativecommons.org/licenses/by/4.0/).

## License and permission findings

| Question | Finding from public record | Status |
|---|---|---|
| What license does the project display? | The project lists **CC BY 4.0**. | Stated at project level only. |
| Are image files separately licensed? | No separate image-file license, image-owner identity, or original-source terms were found in the project record. | **Unresolved.** |
| Are annotations separately licensed? | No separate annotation license or annotation-author statement was found. The project license is displayed for the dataset/project, but the rights chain for the labels is not documented independently. | **Unresolved.** |
| Is commercial use explicitly permitted? | CC BY 4.0 is the project's displayed license and generally permits reuse/adaptation with attribution, subject to the license terms. The record does not establish that the uploader had authority to license every included image or label. | **Not cleared for this dataset.** Obtain rights-holder confirmation for the actual assets. |
| Is AI model training explicitly permitted? | The public project record does not expressly address AI/ML training or downstream use. | **Unresolved.** Request explicit written permission. |
| Is commercial model deployment permitted? | No dataset-specific statement addresses commercial deployment of a trained model. The CC BY badge alone does not resolve the unverified source-rights chain. | **Unresolved.** Request explicit written permission. |
| May trained weights be redistributed? | No statement addresses redistribution of trained weights, and there is no explanation of whether the weight license is expected to inherit or otherwise be constrained by the dataset terms. | **Unresolved.** Request explicit written permission and any conditions. |
| Is the task suitable? | Only one generic `Damaged` object-detection class is documented. No definition or evidence establishes coverage of fallen poles, broken lamp heads, or exposed wiring. | **Unverified task coverage.** Rights clearance alone would not establish suitability. |

Do not treat public visibility, preview access, ability to fork/export, or a CC BY 4.0 project label as proof that all embedded image and annotation rights were validly granted. Do not download, store, train on, or redistribute the dataset or derived weights unless the relevant rights are documented. This review is a technical diligence record, not legal advice.

## Draft email (not sent)

**To:** support@roboflow.com  
**Fallback:** help@roboflow.com  
**Cc:** legal@roboflow.com (if Roboflow support considers this appropriate)  
**Subject:** Request to verify rights and permissions for StreetLampPole Universe dataset

Dear Roboflow Support,

I am reviewing the Roboflow Universe project **StreetLampPole Computer Vision Dataset** (`https://universe.roboflow.com/jeong-yeonsu/streetlamppole`), attributed on its project page to **Jeong Yeonsu** and published through Roboflow Universe. The page lists 993 images, one object-detection class (`Damaged`), and a CC BY 4.0 license, but does not identify the original image sources or explain whether image and annotation rights are separately licensed.

Could you please forward this request to the dataset creator or provide an authorized contact route? We are seeking written confirmation from the rights holder(s), not an assumption based only on the project's public availability or license badge.

Before obtaining or using any files, could the creator or appropriate rights holder confirm the following for **both the image files and annotations**, including any third-party source materials:

1. The original source and creator/owner of the images, who created the annotations, and whether the dataset uploader has authority to grant the requested rights.
2. The exact license or written permission applying to the image files and, separately, to the annotation files. If they have different terms, please identify each set of terms.
3. Whether we may download and store the dataset in a private project workspace for the uses below, including any attribution, access, retention, or redistribution conditions.
4. Whether we may use the images and annotations to train and evaluate a streetlight **physical-damage detection** model as part of an academic project.
5. Whether commercial deployment of a model trained using this dataset is permitted in the future, including paid or publicly available services.
6. Whether we may distribute trained model weights derived from training on this dataset, and under what license, attribution, notice, or other conditions. Please clarify separately whether redistribution of dataset files or labels is permitted; we do not assume that permission to distribute weights also permits redistribution of the source data.
7. Whether the `Damaged` labels include defined examples for fallen/leaning poles, broken or detached lamp heads, and exposed wiring, and whether any of these examples or annotations come from another dataset or third-party source.

If the requested uses are not covered by the current CC BY 4.0 designation, please let us know whether the creator/rightsholder can provide a written license or permission that expressly covers them. If Roboflow cannot verify or relay rights-holder permission, please confirm that so we can exclude the dataset from our project.

We will not download, store, train on, or redistribute this dataset or trained weights unless the necessary permissions and conditions are clear in writing.

Thank you for your help,

SafeWalk Deep Learning Team

## Permission still required

The project creator or the actual image/annotation rights holders must provide written confirmation that:

1. They own or are authorized to license the **images and annotations separately**, with the original sources identified and any third-party terms disclosed.
2. SafeWalk may **download and store** the data for the stated project.
3. SafeWalk may use it for **academic model training and evaluation**.
4. SafeWalk may **commercially deploy** the resulting model in the future.
5. SafeWalk may **redistribute trained model weights**, with the applicable license and attribution/notice/other conditions stated.

Until these confirmations are received and reviewed, commercial use, model training, deployment, and trained-weight redistribution remain unapproved. The dataset's physical-damage label definitions and coverage also need clarification before it can be considered suitable for the requested damage task.
