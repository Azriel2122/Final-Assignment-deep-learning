
# APP OVERVIEW: Streamlit interface for the trained MobileNetV3-Small classifier.
# load_model() loads the saved checkpoint; predict() mirrors research preprocessing and returns top-5 classes.
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image, ImageOps
import torch
import torch.nn as nn
from torchvision import models, transforms

st.set_page_config(page_title="Fresh Produce Identifier", page_icon="🥬", layout="centered")
st.title("Fresh Produce Identifier")
st.caption("Main model: MobileNetV3-Small | RGB image classification")

BASE=Path(__file__).parent
CKPT=BASE/"mobilenetv3_small_produce.pth"
NUTRITION=BASE/"nutrition_reference.csv"

@st.cache_resource
def load_model():
    """Load the exported MobileNetV3-Small checkpoint once and cache it for app sessions."""
    try:
        ck=torch.load(CKPT,map_location="cpu",weights_only=False)
    except TypeError:
        ck=torch.load(CKPT,map_location="cpu")
    names=ck["class_names"]; n=int(ck["num_classes"])
    net=models.mobilenet_v3_small(weights=None)
    net.classifier[-1]=nn.Linear(net.classifier[-1].in_features,n)
    net.load_state_dict(ck["state_dict"],strict=True)
    net.eval()
    return net,ck

if not CKPT.exists():
    st.error("Model checkpoint not found. Place mobilenetv3_small_produce.pth beside app.py.")
    st.stop()

model,ckpt=load_model()
classes=ckpt["class_names"]
img_size=int(ckpt.get("image_size",224))
mode=ckpt.get("preprocess_mode","letterbox")
mean=ckpt["normalization"]["mean"]; std=ckpt["normalization"]["std"]
pad=tuple(ckpt.get("padding_rgb",[124,116,104]))
transform=transforms.Compose([transforms.ToTensor(),transforms.Normalize(mean,std)])

def predict(im):
    """Apply checkpoint-matched preprocessing and return the five highest-scoring classes."""
    im=im.convert("RGB")
    if mode=="letterbox":
        im=ImageOps.pad(im,(img_size,img_size),method=Image.Resampling.LANCZOS,color=pad)
    elif mode=="stretch":
        im=im.resize((img_size,img_size),Image.Resampling.LANCZOS)
    x=transform(im).unsqueeze(0)
    with torch.no_grad():
        probs=torch.softmax(model(x),dim=1)[0].numpy()
    order=np.argsort(probs)[::-1][:min(5,len(classes))]
    return [{"class":classes[int(i)],"score":float(probs[i])} for i in order]

upload=st.file_uploader("Upload a fruit or vegetable image",type=["jpg","jpeg","png"])
camera=st.camera_input("Or take a photo")
source=upload if upload is not None else camera
if source is not None:
    image=Image.open(source).convert("RGB")
    st.image(image,caption="Input photograph",use_container_width=True)
    results=predict(image)
    st.subheader("Predicted produce category")
    st.metric(results[0]["class"],f"Score: {results[0]['score']:.1%}")
    st.caption("Scores are model confidence outputs and have not been calibrated as real-world probabilities.")
    st.write("Top predictions")
    st.dataframe(pd.DataFrame(results),use_container_width=True,hide_index=True)
    if NUTRITION.exists():
        nut=pd.read_csv(NUTRITION)
        row=nut[nut["class"].astype(str).str.strip()==results[0]["class"]]
        st.subheader("Reference nutritional information")
        if row.empty:
            st.info("No verified nutrition reference is available for this class yet.")
        else:
            vals=row.iloc[0]
            fields=["energy_kcal_per_100g","protein_g_per_100g","carbohydrate_g_per_100g","fat_g_per_100g","fiber_g_per_100g"]
            visible={k:vals.get(k) for k in fields if pd.notna(vals.get(k)) and str(vals.get(k)).strip()!=""}
            if visible: st.table(pd.DataFrame([visible]).T.rename(columns={0:"per 100 g"}))
            else: st.info("Nutrition fields are blank. Add verified values to nutrition_reference.csv.")
            if pd.notna(vals.get("source")): st.caption("Reference source: "+str(vals.get("source")))
        st.warning("Nutrition values are generic reference values for the predicted produce category. They are not measured from this individual photograph.")
    else:
        st.info("Optional nutrition_reference.csv was not found. The app currently provides produce identification only.")

st.divider()
st.caption("Scope: this prototype identifies produce categories from RGB photographs. It does not assess freshness, ripeness, spoilage, food safety, shelf life, or the item's chemical nutrient composition.")
