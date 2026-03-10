import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import plotly.express as px
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.figure_factory as ff

# --- 1. CONFIGURACIÓN DE PÁGINA ---
st.set_page_config(page_title="Marketing AI", layout="wide")

st.title("Inteligencia Artificial (Marketing)")
st.write("Exploración de datos y Segmentación 2D/3D.")
st.markdown("---")

# --- CARGA DE DATOS (DOBLE CARGA) ---
@st.cache_data
def load_data():
    df_raw = pd.read_csv('sales_data_sample.csv', encoding='latin-1')
    df_ia = pd.read_csv('datos_listos_para_ia.csv')
    return df_raw, df_ia

df_raw, df_model_data = load_data()

# --- MÉTRICAS SUPERIORES ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total de Clientes/Pedidos", f"{len(df_raw)}")
col2.metric("Variables Analizadas", f"{len(df_model_data.columns)}")
col3.metric("Ventas Totales", f"${df_raw['SALES'].sum():,.2f}" if 'SALES' in df_raw.columns else "N/A")
col4.metric("Modelo de IA", "K-Means")
st.write("")

# --- PESTAÑAS ---
tab1, tab2, tab3 = st.tabs(["📈 1. EDA y Visualizaciones", "🤖 2. Modelo (Codo, 2D y 3D)", "💼 3. Perfil de Clústeres"])

# ==========================================
# PESTAÑA 1: EXPLORACIÓN DE DATOS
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

    col_bar1, col_bar2 = st.columns(2)
    with col_bar1:
        st.write("**Frecuencia por País (COUNTRY)**")
        barplot_visualization_st('COUNTRY')
        st.caption("Muestra qué países generan más volumen de pedidos.")
    with col_bar2:
        st.write("**Frecuencia por Estado (STATUS)**")
        barplot_visualization_st('STATUS')
        st.caption("Útil para identificar pedidos retenidos o cancelados.")

    st.markdown("---")
    st.subheader("2. Distribuciones y Correlaciones (Inicial)")
    col_dist, col_corr = st.columns(2)
    
    with col_dist:
        st.write("**Distribución de Ventas (Distplot)**")
        if 'SALES' in df_raw.columns:
            ventas = df_raw['SALES'].dropna().tolist()
            fig_hist = ff.create_distplot([ventas], ['Ventas'], bin_size=200, colors=['#4C78A8'])
            st.plotly_chart(fig_hist, use_container_width=True)
            st.info("💡 **Interpretación:** La mayoría de las ventas se concentran en rangos bajos; los picos aislados a la derecha son pedidos de alto valor.")

    with col_corr:
        st.write("**Matriz de Correlación (Datos Crudos)**")
        cols_num = df_raw.select_dtypes(include=['float64', 'int64']).columns[:9]
        corr_matrix = df_raw[cols_num].corr()
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.heatmap(corr_matrix, annot=True, cbar=False, ax=ax, cmap="viridis", fmt=".2f", annot_kws={"size": 8})
        st.pyplot(fig)
        st.info("💡 **Interpretación:** Los cuadros más claros indican variables que crecen juntas (ej. cantidad pedida vs. precio total).")

    st.markdown("---")
    st.subheader("3. Matriz de Dispersión (Scatter Matrix)")
    if len(cols_num) > 0:
        with st.expander("Haz clic para ver la matriz de dispersión"):
            cols_scatter = cols_num[:5] 
            color_col = 'MONTH_ID' if 'MONTH_ID' in df_raw.columns else None
            fig_scatter = px.scatter_matrix(df_raw, dimensions=cols_scatter, color=color_col)
            fig_scatter.update_layout(width=1000, height=800)
            st.plotly_chart(fig_scatter, use_container_width=True)
            st.write("Esta matriz compara todas las variables numéricas entre sí para detectar grupos naturales de datos.")

    st.markdown("---")
    st.subheader("4. Tendencia de Ventas (Línea de tiempo)")
    if 'ORDERDATE' in df_raw.columns and 'SALES' in df_raw.columns:
        df_time = df_raw.copy()
        df_time['ORDERDATE'] = pd.to_datetime(df_time['ORDERDATE'])
        sales_df_group = df_time.groupby(by="ORDERDATE")['SALES'].sum().reset_index()
        fig_line = px.line(sales_df_group, x='ORDERDATE', y='SALES', title='Tendencia Histórica de Ventas')
        st.plotly_chart(fig_line, use_container_width=True)
        st.write("Permite visualizar la estacionalidad y picos de venta a través del tiempo.")

# ==========================================
# PESTAÑA 2: EL MODELO K-MEANS
# ==========================================
with tab2:
    st.header("Segmentación K-Means y Reducción (PCA)")
    
    df_model = df_model_data.copy()
    if 'ORDERDATE' in df_model.columns:
        df_model = df_model.drop(columns=['ORDERDATE'])
    if 'QTR_ID' in df_model.columns:
        df_model = df_model.drop(columns=['QTR_ID']) 
    
    df_model = df_model.select_dtypes(include=['float64', 'int64', 'bool'])
    
    if not df_model.empty:
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(df_model)
        
        st.subheader("1. Método del Codo (Encontrar la 'K' ideal)")
        with st.expander("Ver Gráfica del Codo"):
            scores = []
            range_values = range(1, 11)
            for i in range_values:
                kmeans_test = KMeans(n_clusters=i, random_state=42, n_init=10)
                kmeans_test.fit(scaled_data)
                scores.append(kmeans_test.inertia_)
            fig_elbow = px.line(x=list(range_values), y=scores, markers=True, title='Método del Codo', labels={'x': 'N° Clusters', 'y': 'WCSS'})
            st.plotly_chart(fig_elbow, use_container_width=True)
            st.write("Buscamos el punto donde la curva se 'dobla' (el codo). Indica el número óptimo de grupos para no sobreentrenar el modelo.")

        st.markdown("---")
        k_elegido = st.slider("Selecciona el número de Clústeres (K):", min_value=2, max_value=8, value=4)
        kmeans = KMeans(n_clusters=k_elegido, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(scaled_data)
        
        st.write("**Calidad del Modelo**")
        score = silhouette_score(scaled_data, clusters)
        st.metric(label="Silhouette Score", value=f"{score:.2f}")
        st.info("Métrica de validación: Qué tan bien separados están los grupos. Entre más cerca de 1, mejor es la segmentación.")

        st.subheader(f"2. Visualización de {k_elegido} Clústeres (PCA)")
        st.write("Como los humanos no podemos ver en 40 dimensiones, usamos PCA para reducir los datos a las 2 y 3 variables más importantes.")
        
        col_2d, col_3d = st.columns(2)
        with col_2d:
            pca_2d = PCA(n_components=2)
            comp_2d = pca_2d.fit_transform(scaled_data)
            df_pca_2d = pd.DataFrame(data=comp_2d, columns=['pca1', 'pca2'])
            df_pca_2d['cluster'] = clusters.astype(str)
            fig_2d = px.scatter(df_pca_2d, x='pca1', y='pca2', color='cluster', title="Mapa de Clientes 2D")
            st.plotly_chart(fig_2d, use_container_width=True)
        with col_3d:
            pca_3d = PCA(n_components=3)
            comp_3d = pca_3d.fit_transform(scaled_data)
            df_pca_3d = pd.DataFrame(data=comp_3d, columns=['pca1', 'pca2', 'pca3'])
            df_pca_3d['cluster'] = clusters.astype(str)
            fig_3d = px.scatter_3d(df_pca_3d, x='pca1', y='pca2', z='pca3', color='cluster', title="Mapa de Clientes 3D")
            st.plotly_chart(fig_3d, use_container_width=True)

# ==========================================
# PESTAÑA 3: PERFIL DE CLÚSTERES
# ==========================================
with tab3:
    st.header("Análisis de Resultados (Perfilamiento)")
    st.write("Aquí traducimos los colores de la IA a perfiles de clientes reales.")
    
    if not df_model.empty:
        df_perfil = df_model.copy()
        df_perfil['Cluster'] = clusters
        
        st.subheader("1. Promedios Reales por Clúster")
        centros_escalados = kmeans.cluster_centers_
        centros_reales = scaler.inverse_transform(centros_escalados)
        df_centros = pd.DataFrame(data=centros_reales, columns=df_model.columns)
        df_centros.index = [f"Clúster {i}" for i in range(k_elegido)]
        st.dataframe(df_centros.style.highlight_max(axis=0, color='#2c7bb6'))
        st.write("Los valores resaltados en **azul** representan la característica dominante de ese grupo.")

        # --- SEGUNDA MATRIZ DE CORRELACIÓN ---
        st.markdown("---")
        st.subheader("2. Matriz de Correlación Final (Con Clústeres)")
        fig_corr2, ax_corr2 = plt.subplots(figsize=(10, 8))
        sns.heatmap(df_perfil.iloc[:, :10].corr(), annot=True, cmap="coolwarm", ax=ax_corr2)
        st.pyplot(fig_corr2)
        st.write("Muestra cómo el número de clúster asignado se relaciona con el comportamiento de compra.")

        st.markdown("---")
        st.subheader("3. Insights de Negocio Automáticos")
        if 'SALES' in df_centros.columns:
            c_max = df_centros['SALES'].idxmax()
            c_min = df_centros['SALES'].idxmin()
            st.success(f"🏆 **Clientes VIP ({c_max}):** Son el grupo con mayor gasto promedio. Recomendación: Campañas de lealtad premium.")
            st.error(f"⚠️ **Clientes de Bajo Valor ({c_min}):** Son el grupo con menor gasto. Recomendación: Cupones de reactivación.")

        st.markdown("---")
        st.subheader("4. Distribución por Clúster")
        st.write("Estos histogramas permiten ver la 'personalidad' de cada grupo en las variables clave.")
        cols_to_plot = df_model.columns[:6]
        for col in cols_to_plot:
            st.write(f"**Variable: {col}**")
            cols_hist = st.columns(k_elegido)
            for i in range(k_elegido):
                with cols_hist[i]:
                    data_c = df_perfil[df_perfil['Cluster'] == i][col]
                    fig, ax = plt.subplots(figsize=(4, 3))
                    ax.hist(data_c, bins=15, color='skyblue', edgecolor='black')
                    ax.set_title(f'Cluster {i}')
                    st.pyplot(fig)