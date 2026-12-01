import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.figure_factory as ff

# ---------------------------------------------------------------
# Configuración de la página
# ---------------------------------------------------------------
st.set_page_config(
    page_title="EDA Educación Superior Colombia",
    page_icon="🎓",
    layout="wide",
)

st.title("🎓 Dashboard EDA — Educación Superior en Colombia")
st.markdown(
    "Análisis exploratorio de datos **sintéticos** de estudiantes universitarios "
    "en Colombia. Los datos se generan de forma aleatoria con fines educativos."
)

# ---------------------------------------------------------------
# Generación de datos aleatorios (10 columnas, 1000 muestras)
# ---------------------------------------------------------------
@st.cache_data
def generar_datos(n_muestras: int = 1000, semilla: int = 42) -> pd.DataFrame:
    """Genera un dataset sintético de educación superior en Colombia."""
    rng = np.random.default_rng(semilla)

    universidades = [
        "Universidad Nacional", "Universidad de los Andes", "Universidad de Antioquia",
        "Universidad del Valle", "Universidad Industrial de Santander",
        "Pontificia Universidad Javeriana", "Universidad de Cartagena",
        "Universidad Pedagógica Nacional", "Universidad del Cauca",
        "Universidad de Nariño",
    ]
    programas = [
        "Ingeniería de Sistemas", "Medicina", "Derecho", "Administración de Empresas",
        "Psicología", "Contaduría Pública", "Ingeniería Civil", "Enfermería",
        "Economía", "Comunicación Social",
    ]
    departamentos = [
        "Bogotá D.C.", "Antioquia", "Valle del Cauca", "Santander",
        "Cundinamarca", "Atlántico", "Cauca", "Nariño", "Boyacá", "Magdalena",
    ]
    generos = ["Femenino", "Masculino", "Otro"]

    edad = rng.integers(16, 45, size=n_muestras)
    semestre = rng.integers(1, 13, size=n_muestras)
    creditos = np.clip(rng.normal(16, 5, n_muestras).round(), 4, 24).astype(int)

    df = pd.DataFrame({
        "ID_Estudiante": [f"EST-{1000 + i}" for i in range(n_muestras)],
        "Universidad": rng.choice(universidades, n_muestras),
        "Programa": rng.choice(programas, n_muestras),
        "Departamento": rng.choice(departamentos, n_muestras),
        "Edad": edad,
        "Genero": rng.choice(generos, n_muestras, p=[0.52, 0.45, 0.03]),
        "Semestre": semestre,
        "Creditos_Matriculados": creditos,
        "Estrato_Socioeconomico": rng.integers(1, 7, size=n_muestras),
        "Promedio_Academico": np.clip(rng.normal(3.6, 0.55, n_muestras), 1.0, 5.0).round(2),
    })
    return df


# ---------------------------------------------------------------
# Barra lateral: configuración
# ---------------------------------------------------------------
st.sidebar.header("⚙️ Configuración")
n_muestras = st.sidebar.slider("Número de muestras", 100, 5000, 1000, step=100)
semilla = st.sidebar.number_input("Semilla (reproducibilidad)", value=42, step=1)

df = generar_datos(n_muestras=n_muestras, semilla=int(semilla))

# ---------------------------------------------------------------
# Sección 1: Vista general de los datos
# ---------------------------------------------------------------
st.header("1. Vista general del dataset")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Muestras", f"{len(df):,}")
col2.metric("Columnas", df.shape[1])
col3.metric("Promedio académico medio", f"{df['Promedio_Academico'].mean():.2f}")
col4.metric("Créditos promedio", f"{df['Creditos_Matriculados'].mean():.1f}")

with st.expander("🔍 Ver tabla de datos (primeras 50 filas)"):
    st.dataframe(df.head(50), use_container_width=True)

with st.expander("🧾 Diccionario de variables"):
    st.markdown("""
    | Columna | Tipo | Descripción |
    |---|---|---|
    | ID_Estudiante | texto | Identificador único del estudiante |
    | Universidad | categórica | Institución de educación superior |
    | Programa | categórica | Programa académico cursado |
    | Departamento | categórica | Departamento de residencia |
    | Edad | numérica | Edad del estudiante |
    | Genero | categórica | Género autorreportado |
    | Semestre | numérica | Semestre académico actual |
    | Creditos_Matriculados | numérica | Créditos matriculados en el periodo |
    | Estrato_Socioeconomico | numérica | Estrato del hogar (1–6) |
    | Promedio_Academico | numérica | Promedio ponderado acumulado (0–5) |
    """)

# ---------------------------------------------------------------
# Sección 2: Filtros
# ---------------------------------------------------------------
st.header("2. Filtros interactivos")
c1, c2, c3 = st.columns(3)
filtro_unis = c1.multiselect("Universidad", sorted(df["Universidad"].unique()))
filtro_prog = c2.multiselect("Programa", sorted(df["Programa"].unique()))
filtro_estrato = c3.multiselect("Estrato", sorted(df["Estrato_Socioeconomico"].unique()))

df_f = df.copy()
if filtro_unis:
    df_f = df_f[df_f["Universidad"].isin(filtro_unis)]
if filtro_prog:
    df_f = df_f[df_f["Programa"].isin(filtro_prog)]
if filtro_estrato:
    df_f = df_f[df_f["Estrato_Socioeconomico"].isin(filtro_estrato)]

st.info(f"Registros tras filtrar: **{len(df_f):,}**")

# ---------------------------------------------------------------
# Sección 3: Análisis exploratorio (EDA)
# ---------------------------------------------------------------
st.header("3. Análisis exploratorio de datos")

tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Distribuciones", "📦 Comparativas", "🔗 Correlaciones", "📋 Estadísticas"]
)

# --- Tab 1: Distribuciones ---
with tab1:
    c1, c2 = st.columns(2)
    fig = px.histogram(df_f, x="Promedio_Academico", nbins=30, color="Genero",
                       barmode="overlay", opacity=0.75,
                       title="Distribución del promedio académico",
                       labels={"Promedio_Academico": "Promedio (0–5)"})
    c1.plotly_chart(fig, use_container_width=True)

    fig = px.histogram(df_f, x="Edad", nbins=25, color="Genero", barmode="group",
                       title="Distribución de edades por género",
                       labels={"Edad": "Edad (años)"})
    c2.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    conteo = df_f["Universidad"].value_counts().reset_index()
    conteo.columns = ["Universidad", "Estudiantes"]
    fig = px.bar(conteo.sort_values("Estudiantes"), x="Estudiantes", y="Universidad",
                 orientation="h", title="Estudiantes por universidad")
    c1.plotly_chart(fig, use_container_width=True)

    fig = px.pie(df_f, names="Estrato_Socioeconomico",
                 title="Distribución por estrato socioeconómico",
                 labels={"Estrato_Socioeconomico": "Estrato"})
    c2.plotly_chart(fig, use_container_width=True)

# --- Tab 2: Comparativas ---
with tab2:
    fig = px.box(df_f, x="Programa", y="Promedio_Academico", color="Programa",
                 title="Promedio académico por programa",
                 labels={"Promedio_Academico": "Promedio", "Programa": "Programa"})
    fig.update_layout(showlegend=False, xaxis_tickangle=-45)
    st.plotly_chart(fig, use_container_width=True)

    fig = px.box(df_f, x="Estrato_Socioeconomico", y="Promedio_Academico",
                 color="Estrato_Socioeconomico",
                 title="Promedio académico por estrato",
                 labels={"Promedio_Academico": "Promedio",
                         "Estrato_Socioeconomico": "Estrato"})
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    fig = px.scatter(df_f, x="Creditos_Matriculados", y="Promedio_Academico",
                     color="Semestre", size="Edad",
                     title="Créditos matriculados vs. promedio académico",
                     labels={"Creditos_Matriculados": "Créditos matriculados",
                             "Promedio_Academico": "Promedio"})
    st.plotly_chart(fig, use_container_width=True)

# --- Tab 3: Correlaciones ---
with tab3:
    numericas = df_f.select_dtypes(include=[np.number]).columns.tolist()
    if "Estrato_Socioeconomico" in df_f.columns:
        numericas = ["Edad", "Semestre", "Creditos_Matriculados",
                     "Estrato_Socioeconomico", "Promedio_Academico"]
    matriz = df_f[numericas].corr().round(2)
    fig = ff.create_annotated_heatmap(
        z=matriz.values, x=matriz.columns.tolist(), y=matriz.index.tolist(),
        colorscale="RdBu", showscale=True, reversescale=True,
        annotation_text=matriz.values,
    )
    fig.update_layout(title="Matriz de correlación (variables numéricas)")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Nota: al ser datos sintéticos e independientes, las correlaciones "
               "esperadas son cercanas a cero.")

# --- Tab 4: Estadísticas descriptivas ---
with tab4:
    st.subheader("Estadísticas descriptivas (variables numéricas)")
    st.dataframe(df_f.describe().T, use_container_width=True)

    st.subheader("Frecuencias (variables categóricas)")
    cat = st.selectbox("Selecciona una variable", ["Universidad", "Programa",
                                                   "Departamento", "Genero"])
    freq = df_f[cat].value_counts().reset_index()
    freq.columns = [cat, "Frecuencia"]
    freq["Porcentaje (%)"] = (freq["Frecuencia"] / len(df_f) * 100).round(1)
    st.dataframe(freq, use_container_width=True)

    # Valores faltantes
    st.subheader("Valores faltantes")
    faltantes = df_f.isna().sum().reset_index()
    faltantes.columns = ["Columna", "Valores faltantes"]
    st.dataframe(faltantes, use_container_width=True)

# ---------------------------------------------------------------
# Descarga
# ---------------------------------------------------------------
st.header("4. Descargar datos")
csv = df_f.to_csv(index=False).encode("utf-8")
st.download_button("⬇️ Descargar dataset filtrado (CSV)", csv,
                   "educacion_superior_colombia.csv", "text/csv")

st.caption("⚠️ Datos 100% sintéticos generados aleatoriamente. "
           "No representan estadísticas oficiales del SNIES ni del DANE.")
