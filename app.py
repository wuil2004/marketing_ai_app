import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import plotly.express as px
import matplotlib.pyplot as plt
import seaborn as sns

# --- 1. CONFIGURACIÓN DE PÁGINA ---
st.set_page_config(page_title="Marketing AI", layout="wide")

st.title("📊 Dashboard de Inteligencia Artificial (Marketing)")
st.write("Exploración de datos y Segmentación 2D/3D basada en el Jupyter Notebook original.")
st.markdown("---")

# --- CARGA DE DATOS ---
@st.cache_data
def load_data():
    data = pd.read_csv('datos_listos_para_ia.csv')
    return data

df = load_data()

# --- PESTAÑAS ---
tab1, tab2, tab3 = st.tabs(["📈 1. EDA y Correlaciones", "🤖 2. Modelo (Codo, 2D y 3D)", "💼 3. Perfil de Clústeres"])

# ==========================================
# PESTAÑA 1: EXPLORACIÓN DE DATOS (HEATMAP)
# ==========================================
with tab1:
    st.header("Análisis Exploratorio")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Mapa de Calor (Correlaciones)")
        st.write("Idéntico al `sns.heatmap` de tu notebook.")
        # Tomar las primeras columnas numéricas como hiciste en tu código
        cols_num = df.select_dtypes(include=['float64', 'int64']).columns[:9]
        corr_matrix = df[cols_num].corr()
        
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(corr_matrix, annot=True, cbar=False, ax=ax, cmap="viridis")
        st.pyplot(fig)
        
    with col2:
        st.subheader("Distribución de Ventas")
        if 'SALES' in df.columns:
            fig_hist = px.histogram(df, x="SALES", nbins=40, color_discrete_sequence=['#4C78A8'])
            st.plotly_chart(fig_hist, use_container_width=True)

# ==========================================
# PESTAÑA 2: EL MODELO K-MEANS (CODO, 2D Y 3D)
# ==========================================
with tab2:
    st.header("Segmentación K-Means y Reducción (PCA)")
    
    # Preprocesamiento
    df_model = df.copy()
    if 'ORDERDATE' in df_model.columns:
        df_model = df_model.drop(columns=['ORDERDATE'])
    df_model = df_model.select_dtypes(include=['float64', 'int64', 'bool'])
    
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(df_model)
    
    # --- MÉTODO DEL CODO ---
    st.subheader("1. Método del Codo (Encontrar la 'K' ideal)")
    with st.expander("Haz clic aquí para ver la Gráfica del Codo (WCSS)"):
        st.write("Cálculo de Inercia (Suma de cuadrados) para 1 a 14 clústeres:")
        scores = []
        range_values = range(1, 15)
        for i in range_values:
            kmeans_test = KMeans(n_clusters=i, random_state=42, n_init=10)
            kmeans_test.fit(scaled_data)
            scores.append(kmeans_test.inertia_)
            
        fig_elbow = px.line(x=list(range_values), y=scores, markers=True, 
                            title='Encontrar el número correcto de clusters', 
                            labels={'x': 'N° Clusters', 'y': 'WCSS'})
        st.plotly_chart(fig_elbow, use_container_width=True)

    st.markdown("---")
    
    # --- MODELO INTERACTIVO 2D Y 3D ---
    k_elegido = st.slider("Selecciona el número de Clústeres (K) basado en el Codo:", min_value=2, max_value=10, value=5)
    
    kmeans = KMeans(n_clusters=k_elegido, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(scaled_data)
    
    st.subheader(f"2. Visualización de {k_elegido} Clústeres (PCA)")
    col_2d, col_3d = st.columns(2)
    
    with col_2d:
        st.write("**Gráfica 2D (PCA 2 componentes)**")
        pca_2d = PCA(n_components=2)
        comp_2d = pca_2d.fit_transform(scaled_data)
        df_pca_2d = pd.DataFrame(data=comp_2d, columns=['pca1', 'pca2'])
        df_pca_2d['cluster'] = clusters.astype(str)
        
        fig_2d = px.scatter(df_pca_2d, x='pca1', y='pca2', color='cluster', 
                            color_discrete_sequence=px.colors.qualitative.Plotly)
        st.plotly_chart(fig_2d, use_container_width=True)
        
    with col_3d:
        st.write("**Gráfica 3D (PCA 3 componentes)**")
        pca_3d = PCA(n_components=3)
        comp_3d = pca_3d.fit_transform(scaled_data)
        df_pca_3d = pd.DataFrame(data=comp_3d, columns=['pca1', 'pca2', 'pca3'])
        df_pca_3d['cluster'] = clusters.astype(str)
        
        # El 3D Scatterplot tal cual lo hiciste en tu libreta
        fig_3d = px.scatter_3d(df_pca_3d, x='pca1', y='pca2', z='pca3',
                               color='cluster', opacity=0.7, size_max=10,
                               color_discrete_sequence=px.colors.qualitative.Plotly)
        fig_3d.update_layout(margin=dict(l=0, r=0, b=0, t=0))
        st.plotly_chart(fig_3d, use_container_width=True)

# ==========================================
# PESTAÑA 3: PERFIL DE CLÚSTERES
# ==========================================
with tab3:
    st.header("Análisis de Resultados (¿Qué significa cada Clúster?)")
    df_perfil = df_model.copy()
    df_perfil['Cluster'] = clusters.astype(str)
    
    perfil_promedio = df_perfil.groupby('Cluster').mean()
    st.dataframe(perfil_promedio.style.highlight_max(axis=0, color='#2c7bb6').highlight_min(axis=0, color='#d7191c'))