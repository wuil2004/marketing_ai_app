import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import plotly.express as px
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.figure_factory as ff

# --- 1. CONFIGURACIÓN DE PÁGINA (Tema y Layout) ---
st.set_page_config(page_title="Marketing AI Dashboard", layout="wide")

# Estilo CSS personalizado para hacer la app más moderna
st.markdown("""
    <style>
    .main {background-color: #f8f9fa;}
    h1 {color: #1f77b4;}
    .stMetric {background-color: white; padding: 15px; border-radius: 10px; box-shadow: 0 4px 6px rgba(0,0,0,0.1);}
    </style>
""", unsafe_allow_html=True)

# --- 2. CARGA DE DATOS ---
@st.cache_data
def load_data():
    df_raw = pd.read_csv('sales_data_sample.csv', encoding='latin-1')
    df_ia = pd.read_csv('datos_listos_para_ia.csv')
    if 'ORDERDATE' in df_raw.columns:
        df_raw['ORDERDATE'] = pd.to_datetime(df_raw['ORDERDATE'])
    return df_raw, df_ia

df_raw, df_model_data = load_data()

# --- 3. BARRA LATERAL (FRONTEND MEJORADO) ---
st.sidebar.markdown("## Panel")
st.sidebar.caption("Navega por los módulos del modelo")
st.sidebar.divider()

# Agrupamos el menú para que sea más intuitivo
opcion_principal = st.sidebar.radio(
    "MÓDULOS DISPONIBLES:",
    [
        " 1. Tablas y Resumen",
        " 2. Gráficos de Frecuencias",
        " 3. Tendencias de Ventas",
        " 4. Matriz de Correlación",
        " 5. Método del Codo",
        " 6. Mapas PCA (2D y 3D)",
        " 7. Clústeres/histograma"
    ]
)

st.sidebar.divider()
#st.sidebar.info(" **Tip:** Ajusta el K en las opciones 6 y 7 para ver cómo cambia el modelo en tiempo real.")

# --- 4. CABECERA PRINCIPAL Y KPIs ---
st.title(" Marketing AI")
st.markdown("Analítica avanzada y segmentación de clientes propulsada por Machine Learning.")

# Tarjetas de métricas globales (Siempre visibles)
col_kpi1, col_kpi2, col_kpi3, col_kpi4 = st.columns(4)
col_kpi1.metric("Total de Registros", f"{len(df_raw):,}")
col_kpi2.metric("Variables Analizadas", f"{len(df_model_data.columns)}")
if 'SALES' in df_raw.columns:
    col_kpi3.metric("Ingresos Totales", f"${df_raw['SALES'].sum():,.0f}")
else:
    col_kpi3.metric("Ingresos Totales", "N/A")
col_kpi4.metric("Estado del Modelo", "Entrenado ")
st.markdown("---")

# ==========================================
# VISTAS DEL MENÚ
# ==========================================

if opcion_principal == " 1. Tablas y Resumen":
    st.header("Exploración Inicial de Datos")
    
    tab_raw, tab_ia = st.tabs([" Dataset sin procesar", " Dataset procesado"])
    
    with tab_raw:
        # Se elimina use_container_width y se reemplaza por el método moderno (o se quita, ya que por defecto Streamlit 1.30+ ajusta bien las columnas anchas)
        st.dataframe(df_raw.head(100))
        c1, c2 = st.columns(2)
        with c1:
            st.caption("Valores Nulos")
            st.dataframe(df_raw.isnull().sum().reset_index(name='Nulos').rename(columns={'index': 'Columna'}))
        with c2:
            st.caption("Tipos de Datos")
            st.dataframe(df_raw.dtypes.astype(str).reset_index(name='Tipo').rename(columns={'index': 'Columna'}))
            
    with tab_ia:
        st.caption("Matriz con variables Dummies listas para el modelo K-Means.")
        st.dataframe(df_model_data.head(100))

# ------------------------------------------
elif opcion_principal == " 2. Gráficos de Frecuencias":
    st.header("Análisis de Frecuencias")
    
    # Selector moderno horizontal
    variable_barra = st.radio("Filtro de visualización:", ['COUNTRY', 'STATUS', 'PRODUCTLINE', 'DEALSIZE'], horizontal=True)
    
    if variable_barra in df_raw.columns:
        counts = df_raw[variable_barra].value_counts()
        fig = px.bar(
            x=counts.index, y=counts.values, color=counts.index, 
            height=500, labels={'x': variable_barra, 'y': 'Volumen de Transacciones'},
            color_discrete_sequence=px.colors.qualitative.Pastel
        )
        st.plotly_chart(fig, width='stretch')

# ------------------------------------------
elif opcion_principal == " 3. Tendencias de Ventas":
    st.header("Distribución y Serie de Tiempo")
    
    tipo_grafico = st.radio("Selecciona la perspectiva:", ["Histograma de Ventas (Distplot)", " Línea de Tiempo (Evolución)"], horizontal=True)
    
    if "Histograma" in tipo_grafico and 'SALES' in df_raw.columns:
        ventas = df_raw['SALES'].dropna().tolist()
        fig_hist = ff.create_distplot([ventas], ['Ingresos por Venta'], bin_size=200, colors=['#1f77b4'])
        st.plotly_chart(fig_hist, width='stretch')
        
    elif "Línea" in tipo_grafico and 'ORDERDATE' in df_raw.columns and 'SALES' in df_raw.columns:
        sales_df_group = df_raw.groupby(by="ORDERDATE")['SALES'].sum().reset_index()
        fig_line = px.line(sales_df_group, x='ORDERDATE', y='SALES', markers=True)
        fig_line.update_traces(line_color='#ff7f0e')
        st.plotly_chart(fig_line, width='stretch')

# ------------------------------------------
elif opcion_principal == " 4. Matriz de Correlación":
    st.header("Correlación de Variables")
    st.write("Identifica qué variables numéricas tienen relaciones matemáticas fuertes.")
    
    cols_num = df_raw.select_dtypes(include=['float64', 'int64']).columns[:9]
    if len(cols_num) > 0:
        corr_matrix = df_raw[cols_num].corr()
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.heatmap(corr_matrix, annot=True, cbar=True, ax=ax, cmap="RdBu_r", fmt=".2f", annot_kws={"size": 10}, linewidths=.5)
        st.pyplot(fig)

# ------------------------------------------
elif opcion_principal == " 5. Método del Codo":
    st.header("Método del Codo")
    st.write("Buscamos el punto de inflexión para determinar el número ideal de clústeres.")
    
    df_model = df_model_data.select_dtypes(include=['float64', 'int64', 'bool']).dropna()
    if 'ORDERDATE' in df_model.columns:
        df_model = df_model.drop(columns=['ORDERDATE'])
        
    if not df_model.empty:
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(df_model)
        
        scores = []
        range_values = range(1, 11)
        for i in range_values:
            kmeans_test = KMeans(n_clusters=i, random_state=42, n_init=10)
            kmeans_test.fit(scaled_data)
            scores.append(kmeans_test.inertia_)
            
        fig_elbow = px.line(x=list(range_values), y=scores, markers=True, labels={'x': 'N° Clusters (K)', 'y': 'Inercia (WCSS)'})
        fig_elbow.update_traces(line_color='#2ca02c', marker=dict(size=10))
        st.plotly_chart(fig_elbow, width='stretch')

# ------------------------------------------
elif opcion_principal == " 6. Mapas PCA (2D y 3D)":
    st.header("Segmentación Dimensional (PCA)")
    
    c1, c2 = st.columns([1, 2])
    with c1:
        k_elegido = st.slider(" Número de Clústeres (K):", 2, 8, 4)
        vista = st.radio(" Vista espacial:", ["Plano 2D", "Espacio 3D"])
    
    df_model = df_model_data.select_dtypes(include=['float64', 'int64', 'bool']).dropna()
    if 'ORDERDATE' in df_model.columns:
        df_model = df_model.drop(columns=['ORDERDATE'])
        
    with c2:
        if not df_model.empty:
            scaler = StandardScaler()
            scaled_data = scaler.fit_transform(df_model)
            kmeans = KMeans(n_clusters=k_elegido, random_state=42, n_init=10)
            clusters = kmeans.fit_predict(scaled_data)
            
            if vista == "Plano 2D":
                pca = PCA(n_components=2)
                comp = pca.fit_transform(scaled_data)
                df_pca = pd.DataFrame(data=comp, columns=['pca1', 'pca2'])
                df_pca['Cluster'] = clusters.astype(str)
                fig_2d = px.scatter(df_pca, x='pca1', y='pca2', color='Cluster', color_discrete_sequence=px.colors.qualitative.Set1)
                st.plotly_chart(fig_2d, width='stretch')
                
            else:
                pca = PCA(n_components=3)
                comp = pca.fit_transform(scaled_data)
                df_pca = pd.DataFrame(data=comp, columns=['pca1', 'pca2', 'pca3'])
                df_pca['Cluster'] = clusters.astype(str)
                fig_3d = px.scatter_3d(df_pca, x='pca1', y='pca2', z='pca3', color='Cluster', color_discrete_sequence=px.colors.qualitative.Set1)
                fig_3d.update_layout(margin=dict(l=0, r=0, b=0, t=0))
                st.plotly_chart(fig_3d, width='stretch')

# ------------------------------------------
elif opcion_principal == " 7. Clústeres/histograma":
    st.header("Análisis de Perfiles de Clientes")
    
    k_elegido = st.slider(" Ajustar K para analizar perfiles:", min_value=2, max_value=8, value=4)
    
    df_model = df_model_data.select_dtypes(include=['float64', 'int64', 'bool']).dropna()
    if 'ORDERDATE' in df_model.columns:
        df_model = df_model.drop(columns=['ORDERDATE'])
        
    if not df_model.empty:
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(df_model)
        kmeans = KMeans(n_clusters=k_elegido, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(scaled_data)
        
        with st.expander(" Ver Tabla de Promedios Reales (Centros del Clúster)", expanded=True):
            centros_reales = scaler.inverse_transform(kmeans.cluster_centers_)
            df_centros = pd.DataFrame(data=centros_reales, columns=df_model.columns)
            df_centros.index = [f"Clúster {i}" for i in range(k_elegido)]
            # También eliminamos use_container_width aquí
            st.dataframe(df_centros.style.highlight_max(axis=0, color='#d4edda'))
            st.caption("Valores resaltados en verde indican el dominio de esa variable en dicho clúster.")
        
        st.markdown("### Distribución por Variable")
        st.info("Desplázate hacia abajo para ver cómo se comporta cada variable dentro de los distintos grupos.")
        
        df_perfil = df_model.copy()
        df_perfil['Cluster'] = clusters
        
        # Iteración de histogramas
        for col_hist in df_model.columns:
            # Etiqueta simple y directa
            st.write(f" `{col_hist}`")
            
            cols_hist = st.columns(k_elegido)
            for i in range(k_elegido):
                with cols_hist[i]:
                    data_c = df_perfil[df_perfil['Cluster'] == i][col_hist].astype(float)
                    fig, ax = plt.subplots(figsize=(4, 2.5))
                    
                    # Paleta dinámica para que cada clúster tenga su tono
                    colores_cluster = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00', '#ffff33', '#a65628', '#f781bf']
                    color_actual = colores_cluster[i % len(colores_cluster)]
                    
                    ax.hist(data_c, bins=15, color=color_actual, edgecolor='white', alpha=0.8)
                    ax.set_title(f'Grupo {i}', fontsize=10, fontweight='bold')
                    ax.spines['top'].set_visible(False)
                    ax.spines['right'].set_visible(False)
                    
                    st.pyplot(fig)
                    plt.close(fig)
            
            st.write("---") # Pequeño espacio entre filas
