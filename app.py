
import streamlit as st
import pandas as pd
import os
from PIL import Image

st.set_page_config(page_title="Alzheimer's Motif Discovery", layout="wide")

st.title("🧬 Alzheimer's Genomic Motif Discovery Dashboard")
st.markdown("### Hybrid PSO-GA Framework + Deep Learning Validation")

# Sidebar
st.sidebar.header("Navigation")
page = st.sidebar.radio("Go to", ["Hybrid PSO-GA Results", "Deep Learning Validation", "Motif Scanner"])

if page == "Hybrid PSO-GA Results":
    st.header("Phase 2: Hybrid PSO-GA Findings")
    
    # Load Results CSV
    if os.path.exists("alzheimer_motif_discovery_results_hybrid.csv"):
        df = pd.read_csv("alzheimer_motif_discovery_results_hybrid.csv")
        st.dataframe(df)
        
        # Metrics Visualization
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Avg Accuracy", f"{df['Classification_Accuracy'].mean()*100:.1f}%")
        with col2:
            st.metric("Max Enrichment", f"{df['Fitness_Enrichment'].max():.2f}")
        with col3:
            st.metric("Avg Stability", f"{df['Fitness_Stability'].mean():.2f}")
            
        st.subheader("Discovered Motif Logos")
        genes = ["APP", "PSEN1", "PSEN2"]
        cols = st.columns(3)
        for idx, gene in enumerate(genes):
            img_path = f"results/{gene}_motif_logo.png"
            with cols[idx]:
                st.write(f"**{gene} Gene**")
                if os.path.exists(img_path):
                    st.image(img_path, use_column_width=True)
                else:
                    st.warning("Logo not found.")
    else:
        st.error("Results CSV not found. Please run the project analysis first.")

elif page == "Deep Learning Validation":
    st.header("Phase 3: Deep Learning Validation")
    st.markdown("A **CNN-Attention Model** was trained on the augmented data to validate the motifs.")
    
    genes = ["APP", "PSEN1", "PSEN2"]
    
    st.subheader("Attention Heatmaps (Explainability)")
    st.write("These heatmaps show where the Deep Learning model focuses its attention to classify a sequence as 'Unhealthy'. A sharp peak indicates the model found the injected motif.")
    
    cols = st.columns(3)
    for idx, gene in enumerate(genes):
        heatmap_path = f"results/{gene}_attention_heatmap.png"
        with cols[idx]:
            st.write(f"**{gene} Attention Map**")
            if os.path.exists(heatmap_path):
                st.image(heatmap_path, use_column_width=True, caption=f"Peak indicates motif location")
            else:
                st.info("Train the model to generate heatmaps.")
                
    if st.button("Train DL Models & Generate Heatmaps"):
        st.write("Running training script... (Check terminal for progress)")
        os.system("python train_validation.py")
        st.success("Training complete! Refresh the page.")

elif page == "Motif Scanner":
    st.header("🧬 DNA Motif Scanner")
    st.write("Check if a bespoke DNA sequence contains the Alzheimer's Motifs discovered by our algorithm.")
    
    seq_input = st.text_area("Enter DNA Sequence (ACGT):", height=150).upper()
    
    motifs = {
        "APP": "GATCGATCGT",
        "PSEN1": "CCCGGGTTTA",
        "PSEN2": "AAATTTGCGC"
    }
    
    if st.button("Scan Sequence"):
        if seq_input:
            found = False
            for gene, motif in motifs.items():
                if motif in seq_input:
                    st.success(f"✅ Found **{gene}** motif (`{motif}`) at position {seq_input.find(motif)}")
                    found = True
            if not found:
                st.error("❌ No known Alzheimer's motifs found in this sequence.")
        else:
            st.warning("Please enter a sequence.")

st.sidebar.markdown("---")
st.sidebar.info("Developed for Final Year Project Review")
