<p align="center">
 <img src="https://user76525.na.imgto.link/public/20261216/06f7c5bd4a3b1aeda9e1e6f4-buffalo-net-banner.avif" alt="buffalo-net-banner.avif" width="600"/>
</p>

<h1 align="center">Buffalo-Net</h1>

<p align="center">
  <strong>Open-source Vision-Language AI built for Indian farmers — snap a photo to detect cattle diseases, screen newborn calves (padwa) for roundworms & anemia, and get instant care advice.</strong>
</p>

---

# BuffaloNet-3B
Buffalo-Net (fine-tuned on Qwen2.5-VL-3B): Open-source Vision-Language AI for Indian farmers to detect cattle diseases, screen newborn calves (padwa) for roundworms &amp; anemia, and get instant care advice from a photo.

## Overview
**BuffaloNet-3B** Buffalo-Net (fine-tuned on Qwen2.5-VL-3B):is an open-source multimodal Vision-Language model fine-tuned on `Qwen2.5-VL-3B-Instruct` for Indian livestock healthcare and dairy advisory. In rural India, delayed detection of cattle diseases and high mortality in newborn calves (*taru padwa*) lead to severe financial losses for farmers. Buffalo-Net bridges this gap by analyzing smartphone photos alongside simple symptom descriptions to provide early disease screening, parasitic and anemia checks in calves, breed identification, and actionable first-aid protocols.

## Problems Solved
1. **Adult Cattle & Buffalo Diseases:** Early visual and multimodal screening for high-loss conditions including Foot-and-Mouth Disease (*Khurpaka-Munhpaka*), Mastitis (*Thanela*), Lumpy Skin Disease (LSD), Hemorrhagic Septicemia (*Galaghontu*), Bloat (*Afra*), and Milk Fever.
2. **Neonatal Calf (*Taru Padwa*) Health:** Early detection of gastrointestinal roundworms (**Ascariasis**), **White Scours** (calf diarrhea), **Navel Ill**, and **Anemia** using body posture (pot-belly, dull coat) and lower eyelid (conjunctiva) imagery.
3. **Breed & Care Advisory:** Identifies indigenous Indian breeds (*Murrah*, *Jaffarabadi*, *Mehsana*, *Gir*) and generates age-specific deworming schedules (starting Day 10–14) and simple care instructions.

## Model Architecture & Specifications
* **Base Model:** `Qwen2.5-VL-3B-Instruct`
* **Total Parameters:** 3 Billion (3B) (~45M trainable parameters via 4-bit QLoRA)
* **Context Window:** 32,768 (32K) tokens
* **Fine-Tuning Method:** Parameter-Efficient Fine-Tuning (PEFT / QLoRA, NF4 quantization)
* **Frameworks & Tools:** PyTorch, Hugging Face (`transformers`, `peft`, `trl`, `bitsandbytes`), Unsloth, Gradio

## Datasets
* **Open-Source Bovine Pathology Datasets:** Publicly available image collections from Kaggle and Roboflow covering Lumpy Skin Disease, FMD, Mastitis, and Indian cattle/buffalo breeds.
* **Conjunctival Anemia Data:** FAMACHA-aligned lower eyelid imagery for non-invasive anemia screening.
* **Custom Rural VQA Corpus:** Curated multi-angle livestock and neonatal calf (*taru padwa*) symptom-response pairs tailored for Indian dairy conditions.

## Quick Start

```python
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForVision2Seq

model_id = "techindro/Buffalo-Net-3B"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForVision2Seq.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    device_map="auto"
)

image = Image.open("sample_calf.jpg")
prompt = (
    "This is a 2-month-old buffalo calf (padwa) with a swollen belly and dull coat. "
    "Analyze the image for possible diseases, check anemia risk, and suggest care steps."
)

inputs = processor(text=prompt, images=image, return_tensors="pt").to("cuda")
output = model.generate(**inputs, max_new_tokens=300)
print(processor.decode(output, skip_special_tokens=True))
```

## Target Applications
* **Mobile & Web App:** Farmers snap a photo and receive immediate disease screening and first-aid steps.
* **WhatsApp / Telegram Bot:** Low-bandwidth diagnostic assistant accessible on basic smartphones in villages.
* **Dairy Cooperatives & Field Workers:** Rapid herd health monitoring and automated deworming reminders.

## Author
**Shubham Patel** ([@techindro](https://github.com/techindro)) — Lead Engineer & AI Researcher

## Disclaimer
*Buffalo-Net is a research and decision-support tool intended for early screening and educational awareness. It is not a substitute for professional veterinary diagnosis or prescription. Always consult a certified veterinarian for clinical treatment.*
