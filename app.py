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

# --- CARGA DE DATOS (DOBLE CARGA) ---
@st.cache_data
def load_data():
    # 1. Datos originales para el EDA (Pestaña 1)
    df_raw = pd.read_csv('sales_data_sample.csv', encoding='latin-1')
    
    # 2. Datos numéricos procesados para K-Means (Pestañas 2 y 3)
    df_ia = pd.read_csv('datos_listos_para_ia.csv')
    return df_raw, df_ia

df_raw, df_model_data = load_data()

# --- MÉTRICAS SUPERIORES ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total de Clientes/Pedidos", f"{len(df_raw)}")
col2.metric("Variables Analizadas", f"{len(df_model_data.columns)}")
col3.metric("Ventas Totales", f"${df_raw['SALES'].sum():,.2f}" if 'SALES' in df_raw.columns else "N/A")
col4.metric("Modelo de IA", "K-Means (No Supervisado)")
st.write("")

# --- PESTAÑAS ---
tab1, tab2, tab3 = st.tabs(["📈 1. EDA y Visualizaciones", "🤖 2. Modelo (Codo, 2D y 3D)", "💼 3. Perfil de Clústeres"])

# ==========================================
# PESTAÑA 1: EXPLORACIÓN DE DATOS (EDA EXTENDIDO)
# Usa df_raw (datos originales)
# ==========================================
with tab1:
    st.header("Análisis Exploratorio de Datos (EDA)")
    
    with st.expander("Ver Base de Datos Completa (Original)"):
        st.dataframe(df_raw)

    st.markdown("---")
    st.subheader("1. Frecuencia de Categorías")
    
    def barplot_visualization_st(col_name):
        if col_name in df_raw.columns:
            counts = df_raw[col_name].value_counts()
            fig = px.bar(x=counts.index, y=counts.values, color=counts.index, height=400,
                         labels={'x': col_name, 'y': 'Recuento'})
            st.plotly_chart(fig, use_container_width=True)
        else:
             st.warning(f"La columna '{col_name}' no se encuentra en el dataset.")

    col_bar1, col_bar2 = st.columns(2)
    with col_bar1:
        st.write("**Frecuencia por País (COUNTRY)**")
        barplot_visualization_st('COUNTRY')
    with col_bar2:
        st.write("**Frecuencia por Estado (STATUS)**")
        barplot_visualization_st('STATUS')

    st.markdown("---")
    st.subheader("2. Distribuciones y Correlaciones")
    col_dist, col_corr = st.columns(2)
    
    with col_dist:
        st.write("**Distribución de Ventas ($)**")
        if 'SALES' in df_raw.columns:
            fig_hist = px.histogram(df_raw, x="SALES", nbins=40, color_discrete_sequence=['#4C78A8'])
            st.plotly_chart(fig_hist, use_container_width=True)

    with col_corr:
        st.write("**Mapa de Calor (Correlaciones)**")
        cols_num = df_raw.select_dtypes(include=['float64', 'int64']).columns[:9]
        corr_matrix = df_raw[cols_num].corr()
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.heatmap(corr_matrix, annot=True, cbar=False, ax=ax, cmap="viridis", fmt=".2f", annot_kws={"size": 8})
        st.pyplot(fig)

    st.markdown("---")
    st.subheader("3. Matriz de Dispersión (Scatter Matrix)")
    if len(cols_num) > 0:
        with st.expander("Haz clic para ver la matriz de dispersión (puede tardar en cargar)"):
            cols_scatter = cols_num[:5] 
            color_col = 'MONTH_ID' if 'MONTH_ID' in df_raw.columns else None
            fig_scatter = px.scatter_matrix(df_raw, dimensions=cols_scatter, color=color_col)
            fig_scatter.update_layout(width=1000, height=800)
            st.plotly_chart(fig_scatter, use_container_width=True)

# ==========================================
# PESTAÑA 2: EL MODELO K-MEANS (CODO, 2D Y 3D)
# Usa df_model_data (datos procesados)
# ==========================================
with tab2:
    st.header("Segmentación K-Means y Reducción (PCA)")
    
    df_model = df_model_data.copy()
    if 'ORDERDATE' in df_model.columns:
        df_model = df_model.drop(columns=['ORDERDATE'])
    
    df_model = df_model.select_dtypes(include=['float64', 'int64', 'bool'])
    
    if not df_model.empty:
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(df_model)
        
        # --- MÉTODO DEL CODO ---
        st.subheader("1. Método del Codo (Encontrar la 'K' ideal)")
        with st.expander("Ver Gráfica del Codo (WCSS)"):
            scores = []
            range_values = range(1, 11)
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
        k_elegido = st.slider("Selecciona el número de Clústeres (K):", min_value=2, max_value=8, value=4)
        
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
            
            fig_3d = px.scatter_3d(df_pca_3d, x='pca1', y='pca2', z='pca3',
                                color='cluster', opacity=0.7, size_max=10,
                                color_discrete_sequence=px.colors.qualitative.Plotly)
            fig_3d.update_layout(margin=dict(l=0, r=0, b=0, t=0))
            st.plotly_chart(fig_3d, use_container_width=True)

# ==========================================
# PESTAÑA 3: PERFIL DE CLÚSTERES (HISTOGRAMAS)
# Usa df_model_data (datos procesados)
# ==========================================
with tab3:
    st.header("Análisis de Resultados (¿Qué significa cada Clúster?)")
    
    if not df_model.empty:
        df_perfil = df_model.copy()
        df_perfil['Cluster'] = clusters.astype(str)
        
        st.subheader("1. Promedios por Clúster")
        perfil_promedio = df_perfil.groupby('Cluster').mean()
        st.dataframe(perfil_promedio.style.highlight_max(axis=0, color='#2c7bb6').highlight_min(axis=0, color='#d7191c'))
        
        st.markdown("---")
        st.subheader("2. Distribución de características por Clúster")
        st.write("Histogramas que muestran cómo se distribuyen las variables en cada grupo.")
        
        cols_to_plot = df_model.columns[:6]
        
        for col in cols_to_plot:
            st.write(f"**Distribución de: {col}**")
            cols_hist = st.columns(k_elegido)
            for i in range(k_elegido):
                with cols_hist[i]:
                    data_cluster = df_perfil[df_perfil['Cluster'] == str(i)][col]
                    
                    fig, ax = plt.subplots(figsize=(4, 3))
                    ax.hist(data_cluster, bins=15, color='skyblue', edgecolor='black')
                    ax.set_title(f'Cluster {i}', fontsize=10)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    st.pyplot(fig)